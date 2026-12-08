"""Zero-Flash, Zero-rmmod Per-GPU Native Soft-vBIOS Engine for NVIDIA Tesla V100 (GV100).

Reads each GPU's own BAR0 PROM (0x300000) read-only, validates stock byte assertions
(including PCI ROM magic 0x55AA and BIT 'B' binary version bytes), patches ONLY
explicitly requested fields, recomputes prefix zero-sum checksum tails, and stages
the resulting blob into `/proc/driver/nvidia/gpus/<BDF>/registry` (`vbios=...`).

Hardware Safety Guarantees:
  - Zero SPI flash writes; reboot cleanly reverts to factory EEPROM.
  - Per-card live PROM fingerprint + version verified on EVERY cache load so swapping
    GPUs into the same PCIe slot can NEVER load a mismatched VBIOS or break InfoROM/ECC.
  - Config files (`/etc/volta-doctor/vbios.conf`) NEVER silently bypass risk gates for
    high-power (>350W) or extreme clock/VFE patches.
  - VFE presets never exceed NVIDIA's factory 1.125 V eq2 ceiling and never weaken
    NVIDIA's factory -1093.75 uV/C thermal voltage derating slope.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .constants import (
    PROM_BASE,
    PROM_READ_LEN,
    RM_G503_POWER_WAR_CL,
    SOFT_VBIOS_SUPPORTED_PCI_IDS,
    STOCK_4F_THERMAL_DERATING_UV_C,
    VBIOS_CACHE_DIR,
    VBIOS_CONF_PATH,
    VBIOS_EXTREME_MAX_MHZ,
    VBIOS_MANIFEST_PATH,
    VBIOS_SPECS,
    VBIOS_STOCK_CEIL_MHZ,
    VFE_PRESETS_4F,
)
from .utils import discover_v100_pci, norm_bdf, open_bar0, require_root


@dataclass
class VbiosPlanEntry:
    bdf: str
    clock_mhz: int = VBIOS_STOCK_CEIL_MHZ
    pl_w: Optional[int] = None
    vfe_preset: Optional[str] = None
    allow_high_power: bool = False
    allow_extreme: bool = False


def parse_vbios_metadata(raw: bytes) -> dict:
    """Extract version string, BIT 'B' binary version, BIT 'i' changelist, SKU, and card fingerprint."""
    ver = raw[0xC1:0xCF].decode("ascii", errors="replace").upper().strip("\x00 ")
    cl = None
    build_date = None
    project = None
    bit_b_ver_hex = None
    bit_idx = raw.find(b"\xFF\xB8BIT\x00")
    if bit_idx >= 0 and bit_idx + 12 <= len(raw):
        hdr_sz = raw[bit_idx + 8]
        tok_sz = raw[bit_idx + 9]
        tok_cnt = raw[bit_idx + 10]
        p = bit_idx + hdr_sz
        for i in range(tok_cnt):
            if p + (i + 1) * tok_sz > len(raw):
                break
            tid, _tver, dsz, dptr = struct.unpack_from("<BBHH", raw, p + i * tok_sz)
            if tid == ord("B") and dptr + 5 <= len(raw) and dsz >= 5:
                bit_b_ver_hex = raw[dptr : dptr + 5].hex()
            elif tid == ord("i") and dptr + dsz <= len(raw) and dsz >= 0x40:
                blk = raw[dptr : dptr + dsz]
                cl = struct.unpack_from("<I", blk, 0x07)[0]
                build_date = blk[0x0F:0x17].decode("ascii", errors="replace").strip("\x00 ")
                proj_raw = blk[0x34:0x3C].decode("ascii", errors="replace").strip("\x00 ")
                if proj_raw.isprintable() and len(proj_raw) >= 4:
                    project = proj_raw

    tail_fp = hashlib.sha256(raw[0x3E400:PROM_READ_LEN]).hexdigest()[:16]
    rm_pl_war = bool(project and project.startswith("G5030201") and cl is not None and cl < RM_G503_POWER_WAR_CL)
    return {
        "version": ver,
        "bit_b_ver_hex": bit_b_ver_hex,
        "cl": cl,
        "build_date": build_date,
        "project": project,
        "supported": ver in VBIOS_SPECS,
        "rm_pl_300w_war": rm_pl_war,
        "card_fingerprint": tail_fp,
    }


def dump_prom_readonly(bdf: str) -> bytes:
    """Read 320 KiB BAR0 PROM strictly read-only with PMC_BOOT_0 canary checks."""
    with open_bar0(bdf, writable=False) as bar0:
        return bar0.read_slice(PROM_BASE, PROM_READ_LEN)


def read_prom_identity(bdf: str, retries: int = 3) -> Tuple[str, str]:
    """Quickly read live VBIOS version and InfoROM tail fingerprint from physical BAR0 PROM.

    Prevents stale cache reuse if a different physical GPU was swapped into the same PCI slot.
    """
    last_err: Optional[Exception] = None
    for _ in range(retries):
        try:
            with open_bar0(bdf, writable=False) as bar0:
                head1 = bar0.read_slice(PROM_BASE, 0x100)
                tail1 = bar0.read_slice(PROM_BASE + 0x3E400, PROM_READ_LEN - 0x3E400)
                head2 = bar0.read_slice(PROM_BASE, 0x100)
                tail2 = bar0.read_slice(PROM_BASE + 0x3E400, PROM_READ_LEN - 0x3E400)
                if head1 != head2 or tail1 != tail2:
                    raise RuntimeError(f"{bdf}: unstable live PROM identity read")
                ver = head1[0xC1:0xCF].decode("ascii", errors="replace").upper().strip("\x00 ")
                fp = hashlib.sha256(tail1).hexdigest()[:16]
                return ver, fp
        except Exception as exc:
            last_err = exc
            time.sleep(0.15)
    raise RuntimeError(f"{bdf}: failed reading live PROM identity: {last_err}")


def dump_prom_verified(bdf: str, retries: int = 5) -> bytes:
    """Double-read PROM with retries to eliminate transient cold-SPI read glitches."""
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            r1 = dump_prom_readonly(bdf)
            r2 = dump_prom_readonly(bdf)
            if r1 != r2:
                raise RuntimeError(f"{bdf}: unstable PROM read on attempt {attempt}")
            return r1
        except Exception as exc:
            last_err = exc
            time.sleep(0.25)
    raise RuntimeError(f"{bdf}: failed PROM read after {retries} attempts: {last_err}")


def patch_native_prom(
    bdf: str,
    pci_id: str,
    raw: bytes,
    *,
    clock_mhz: int = VBIOS_STOCK_CEIL_MHZ,
    target_pl_w: Optional[int] = None,
    vfe_preset: Optional[str] = None,
    allow_high_power: bool = False,
    allow_extreme: bool = False,
) -> Tuple[bytes, dict]:
    """Patch a native V100 PROM image in memory with strict assertions and zero-sum tail fixups."""
    if len(raw) != PROM_READ_LEN:
        raise ValueError(f"{bdf}: unexpected PROM length {len(raw)} != {PROM_READ_LEN}")

    meta = parse_vbios_metadata(raw)
    ver = meta["version"]
    if ver not in VBIOS_SPECS:
        raise RuntimeError(f"{bdf}: unsupported native VBIOS {ver!r}")
    spec = VBIOS_SPECS[ver]
    if spec["pci_id"] != pci_id.lower():
        raise RuntimeError(f"{bdf}: PCI ID {pci_id} != expected {spec['pci_id']} for {ver}")

    # Verify binary BIT 'B' version header if BIT table is present
    want_bit_b = spec.get("bit_b_ver_hex")
    if want_bit_b and meta["bit_b_ver_hex"] != want_bit_b:
        raise RuntimeError(
            f"{bdf} ({ver}): BIT 'B' binary version mismatch: got={meta['bit_b_ver_hex']} want={want_bit_b}"
        )

    # Validate clock ceiling bounds
    if clock_mhz < VBIOS_STOCK_CEIL_MHZ or clock_mhz > VBIOS_EXTREME_MAX_MHZ:
        raise ValueError(
            f"{bdf}: target clock {clock_mhz} MHz outside [{VBIOS_STOCK_CEIL_MHZ}, {VBIOS_EXTREME_MAX_MHZ}] MHz"
        )
    if clock_mhz > VBIOS_STOCK_CEIL_MHZ and not allow_extreme:
        raise ValueError(
            f"{bdf}: clock > {VBIOS_STOCK_CEIL_MHZ} MHz ({clock_mhz} MHz) requires allow_extreme / --i-understand-risk"
        )

    # Validate power limit bounds
    stock_pl = spec["stock_pl_w"]
    pl_w = stock_pl if target_pl_w is None else int(target_pl_w)
    max_pl = spec["extreme_max_pl_w"] if allow_high_power else spec["safe_max_pl_w"]
    if pl_w < stock_pl or pl_w > max_pl:
        extra = ""
        if spec.get("rm_pl_clamped"):
            extra = f" — {spec.get('rm_pl_note', '')}"
        elif spec["safe_max_pl_w"] == spec["extreme_max_pl_w"] == stock_pl:
            extra = " — hard hardware electrical limit (connector/VRM safety cap)"
        elif pl_w <= spec["extreme_max_pl_w"]:
            extra = " (pass --allow-high-power --i-understand-risk for dedicated liquid-cooled ceiling)"
        raise ValueError(
            f"{bdf} ({ver}): requested PL={pl_w}W outside allowed range [{stock_pl}, {max_pl}]W{extra}"
        )

    # Validate VFE unlock preset
    if vfe_preset is not None:
        if not allow_extreme:
            raise ValueError(f"{bdf}: VFE voltage curve lift requires allow_extreme / --i-understand-risk")
        if spec.get("vfe_offsets") is None or ver != "88.00.4F.00.09":
            raise ValueError(f"{bdf} ({ver}): VFE curve lift is only verified on 88.00.4F.00.09")
        if vfe_preset not in VFE_PRESETS_4F:
            raise ValueError(f"{bdf}: unknown VFE preset {vfe_preset!r}; choose from {sorted(VFE_PRESETS_4F)}")
        vp = VFE_PRESETS_4F[vfe_preset]
        # Hard safety invariants: never exceed factory 1.125 V eq2 cap, never weaken thermal derating
        if vp["eq0_hi_uv"] > 1_125_000.0 or vp["eq0_slope_uv_c"] > STOCK_4F_THERMAL_DERATING_UV_C:
            raise AssertionError(f"VFE preset {vfe_preset!r} violates hard voltage/thermal-derating safety invariant")

    # Assert all stock bytes before touching anything
    for name, off, want_hex in spec["asserts"]:
        want = bytes.fromhex(want_hex)
        got = raw[off : off + len(want)]
        if got != want:
            raise RuntimeError(
                f"{bdf} ({ver}): stock mismatch at {name} @0x{off:05X}: got={got.hex()} want={want_hex}"
            )
    if vfe_preset is not None:
        for name, off, want_hex in spec["vfe_asserts"]:
            want = bytes.fromhex(want_hex)
            got = raw[off : off + len(want)]
            if got != want:
                raise RuntimeError(
                    f"{bdf} ({ver}): VFE stock mismatch at {name} @0x{off:05X}: got={got.hex()} want={want_hex}"
                )

    # Verify stock checksum blocks are already zero-sum
    for tail in spec["vn_tails"]:
        s = sum(raw[: tail + 1]) & 0xFF
        if s != 0:
            raise RuntimeError(f"{bdf} ({ver}): stock checksum block @0x{tail:05X} not zero-sum (0x{s:02X})")

    buf = bytearray(raw)
    base = spec["clock_base"]
    q = clock_mhz // 4

    # 1) Patch the 5 static clock-ceiling fields while preserving each field's 0x8000 flag bit
    struct.pack_into("<H", buf, base + 0x23, q)
    for rel in (0x6E, 0x97, 0xC0, 0xE9):
        old_w = struct.unpack_from("<H", buf, base + rel)[0]
        flag = old_w & 0x8000
        struct.pack_into("<HH", buf, base + rel, flag | clock_mhz, q)

    # 2) If raising declared ceiling above 1912 MHz, also patch the 4 P-table TLVs + VFE slot14 f32 clamp
    if clock_mhz > VBIOS_STOCK_CEIL_MHZ:
        for tlv_off in spec["tlv_offs"]:
            struct.pack_into("<H", buf, tlv_off, clock_mhz)
        struct.pack_into("<f", buf, spec["slot14_off"], float(clock_mhz))

    # 3) Optionally raise rated + max power limit (both u32s together so PMU never takes the lower one)
    if pl_w != stock_pl:
        pl_mw = pl_w * 1000
        struct.pack_into("<II", buf, spec["power_off"], pl_mw, pl_mw)

    # 4) Optionally patch VFE eq0/eq17 ONLY (eq2 1.125 V ceiling, rail_max 1.175 V, and -1093.75 uV/C slope untouched!)
    if vfe_preset is not None:
        vp = VFE_PRESETS_4F[vfe_preset]
        vo = spec["vfe_offsets"]
        struct.pack_into(
            "<ffff",
            buf,
            vo["eq0"],
            vp["eq0_lo_uv"],
            vp["eq0_hi_uv"],
            vp["eq0_c0_uv"],
            vp["eq0_slope_uv_c"],
        )
        struct.pack_into("<ff", buf, vo["eq17"], vp["eq17_c0"], vp["eq17_c1"])

    # 5) Recompute prefix zero-sum checksum tails in strictly ascending order
    for tail in spec["vn_tails"]:
        buf[tail] = (-sum(buf[:tail])) & 0xFF
        if (sum(buf[: tail + 1]) & 0xFF) != 0:
            raise AssertionError(f"Checksum recomputation failed at 0x{tail:05X}")

    patched = bytes(buf)
    changed = sum(1 for a, b in zip(raw, patched) if a != b)
    info = {
        "bdf": norm_bdf(bdf),
        "pci_id": pci_id.lower(),
        "ver": ver,
        "clock_mhz": clock_mhz,
        "pl_w": pl_w,
        "vfe_preset": vfe_preset,
        "changed_bytes": changed,
        "card_fingerprint": meta["card_fingerprint"],
        "sha256": hashlib.sha256(patched).hexdigest(),
    }
    return patched, info


def read_vbios_conf(
    conf_path: Path,
    devs: Dict[str, Dict[str, str]],
    *,
    allow_high_power: bool = False,
    allow_extreme: bool = False,
) -> Dict[str, VbiosPlanEntry]:
    """Parse `/etc/volta-doctor/vbios.conf`.

    Config files NEVER silently bypass risk gates: opt-in extreme/high-power settings require
    either CLI `--i-understand-risk` (and `--allow-high-power`) or an explicit line
    `I_UNDERSTAND_RISK=YES` in the config file.
    """
    eligible = {b: d for b, d in devs.items() if d["pci_id"] in SOFT_VBIOS_SUPPORTED_PCI_IDS}
    if not conf_path.is_file():
        return {b: VbiosPlanEntry(bdf=b) for b in eligible}

    file_ack_risk = False
    file_ack_hp = False
    plan: Dict[str, VbiosPlanEntry] = {}

    raw_lines = conf_path.read_text(encoding="utf-8").splitlines()
    for raw_ln in raw_lines:
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        up = ln.upper()
        if up == "I_UNDERSTAND_RISK=YES":
            file_ack_risk = True
            continue
        if up == "ALLOW_HIGH_POWER=YES":
            file_ack_hp = True
            continue

    eff_extreme = allow_extreme or file_ack_risk
    eff_hp = (allow_high_power and allow_extreme) or (file_ack_hp and file_ack_risk)

    for raw_ln in raw_lines:
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        up = ln.upper()
        if up in ("I_UNDERSTAND_RISK=YES", "ALLOW_HIGH_POWER=YES"):
            continue
        parts = ln.split()
        tok = parts[0].upper()
        pl_w: Optional[int] = None
        clock_mhz = VBIOS_STOCK_CEIL_MHZ
        vfe_preset: Optional[str] = None
        for p in parts[1:]:
            if p.isdigit():
                pl_w = int(p)
            elif p.startswith("pl=") and p[3:].isdigit():
                pl_w = int(p[3:])
            elif p.startswith("clock=") and p[6:].isdigit():
                clock_mhz = int(p[6:])
            elif p.startswith("vfe="):
                vfe_preset = p[4:].strip().lower() or None

        def _mk(bdf: str) -> VbiosPlanEntry:
            return VbiosPlanEntry(
                bdf=bdf,
                clock_mhz=clock_mhz,
                pl_w=pl_w,
                vfe_preset=vfe_preset,
                allow_high_power=eff_hp,
                allow_extreme=eff_extreme,
            )

        if tok in ("ALL", "ALL_V100"):
            for b in eligible:
                plan.setdefault(b, _mk(b))
        elif tok == "ALL_SXM2":
            for b, d in eligible.items():
                if d["pci_id"] == "10de:1db1":
                    plan.setdefault(b, _mk(b))
        else:
            bdf = norm_bdf(parts[0])
            if bdf in eligible:
                plan[bdf] = _mk(bdf)
    return plan


def load_cached_payload(
    entry_plan: VbiosPlanEntry,
    pci_id: str,
    *,
    manifest_path: Path = VBIOS_MANIFEST_PATH,
    live_fingerprint: Optional[str] = None,
    live_ver: Optional[str] = None,
) -> Optional[Tuple[bytes, dict]]:
    """Load a SHA-256 verified cached soft-vBIOS payload if metadata, version & card fingerprint match."""
    if not manifest_path.is_file():
        return None
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    rec = man.get(entry_plan.bdf)
    if not rec or rec.get("pci_id") != pci_id.lower():
        return None
    ver = rec.get("ver")
    if ver not in VBIOS_SPECS:
        return None
    if live_ver is not None and ver != live_ver:
        return None
    if live_fingerprint is not None and rec.get("card_fingerprint") != live_fingerprint:
        return None

    spec = VBIOS_SPECS[ver]
    want_pl = entry_plan.pl_w if entry_plan.pl_w is not None else spec["stock_pl_w"]
    # Re-enforce safety bounds even on cached blobs so old/tampered cache can never bypass caps
    max_pl = spec["extreme_max_pl_w"] if entry_plan.allow_high_power else spec["safe_max_pl_w"]
    if want_pl < spec["stock_pl_w"] or want_pl > max_pl:
        return None
    if entry_plan.clock_mhz > VBIOS_STOCK_CEIL_MHZ and not entry_plan.allow_extreme:
        return None
    if entry_plan.vfe_preset is not None and (not entry_plan.allow_extreme or entry_plan.vfe_preset not in VFE_PRESETS_4F):
        return None

    if rec.get("pl_w", spec["stock_pl_w"]) != want_pl:
        return None
    if rec.get("clock_mhz", VBIOS_STOCK_CEIL_MHZ) != entry_plan.clock_mhz:
        return None
    if rec.get("vfe_preset") != entry_plan.vfe_preset:
        return None

    blob_path = Path(rec.get("path", ""))
    if not blob_path.is_file():
        return None
    data = blob_path.read_bytes()
    if len(data) != PROM_READ_LEN:
        return None
    if hashlib.sha256(data).hexdigest() != rec.get("sha256"):
        raise RuntimeError(f"{entry_plan.bdf}: cached soft-vBIOS SHA-256 mismatch at {blob_path}")
    return data, rec


def save_cached_payload(
    payload: bytes,
    info: dict,
    *,
    cache_dir: Path = VBIOS_CACHE_DIR,
    manifest_path: Path = VBIOS_MANIFEST_PATH,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = info["bdf"].replace(":", "_") + ".bin"
    blob_path = cache_dir / safe_name
    blob_path.write_bytes(payload)
    try:
        os.chmod(blob_path, 0o600)
    except OSError:
        pass

    man: dict = {}
    if manifest_path.is_file():
        try:
            man = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            man = {}
    man[info["bdf"]] = {**info, "path": str(blob_path)}
    tmp = manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, manifest_path)
    try:
        os.chmod(manifest_path, 0o600)
    except OSError:
        pass


def wait_proc_registry(bdfs: List[str], timeout_s: float = 20.0) -> None:
    if not Path("/proc/driver/nvidia/gpus").is_dir():
        subprocess.run(["modprobe", "nvidia"], check=False)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if all(Path(f"/proc/driver/nvidia/gpus/{b}/registry").is_file() for b in bdfs):
            return
        time.sleep(0.3)
    missing = [b for b in bdfs if not Path(f"/proc/driver/nvidia/gpus/{b}/registry").is_file()]
    raise RuntimeError(f"Timed out waiting for /proc/driver/nvidia/gpus/<BDF>/registry: {missing}")


def apply_vbios_plan(
    entries: List[VbiosPlanEntry],
    *,
    dry_run: bool = False,
    save_cache: bool = False,
    refresh_cache: bool = False,
    use_cache: bool = True,
) -> List[dict]:
    """Build (or load fingerprint-verified cached) native Soft-vBIOS payloads and stage into procfs."""
    if not dry_run:
        require_root("Staging Soft-vBIOS into /proc/driver/nvidia/gpus/<BDF>/registry")
    devs = discover_v100_pci()
    bdfs = [e.bdf for e in entries]
    if not dry_run:
        wait_proc_registry(bdfs)

    results: List[dict] = []
    for ep in entries:
        if ep.bdf not in devs:
            raise RuntimeError(f"{ep.bdf}: not a discovered Tesla V100 device")
        pci_id = devs[ep.bdf]["pci_id"]
        if pci_id not in SOFT_VBIOS_SUPPORTED_PCI_IDS:
            raise RuntimeError(f"{ep.bdf}: PCI ID {pci_id} not supported for native Soft-vBIOS")

        cached = None
        if use_cache and not refresh_cache:
            # ALWAYS verify physical GPU PROM version + InfoROM fingerprint before trusting cache!
            live_ver, live_fp = read_prom_identity(ep.bdf)
            cached = load_cached_payload(
                ep,
                pci_id,
                live_fingerprint=live_fp,
                live_ver=live_ver,
            )

        if cached is not None:
            payload, info = cached
            src = "cache"
        else:
            raw = dump_prom_verified(ep.bdf)
            payload, info = patch_native_prom(
                ep.bdf,
                pci_id,
                raw,
                clock_mhz=ep.clock_mhz,
                target_pl_w=ep.pl_w,
                vfe_preset=ep.vfe_preset,
                allow_high_power=ep.allow_high_power,
                allow_extreme=ep.allow_extreme,
            )
            src = "prom"
            if save_cache and not dry_run:
                save_cached_payload(payload, info)

        reg_path = Path(f"/proc/driver/nvidia/gpus/{ep.bdf}/registry")
        if not dry_run:
            with open(reg_path, "wb") as f:
                f.write(b"vbios=" + payload)
            rb = reg_path.read_text(encoding="utf-8", errors="replace").strip()
            if "vbios" not in rb:
                raise RuntimeError(f"{ep.bdf}: registry readback missing 'vbios': {rb!r}")
        else:
            rb = "(dry-run)"

        results.append({**info, "source": src, "registry": rb, "dry_run": dry_run})
    return results


def read_registry_state(bdf: str) -> str:
    reg = Path(f"/proc/driver/nvidia/gpus/{norm_bdf(bdf)}/registry")
    if not reg.is_file():
        return "missing"
    try:
        txt = reg.read_text(encoding="utf-8", errors="replace").strip()
        return txt if txt else "empty"
    except Exception as exc:
        return f"err:{exc}"
