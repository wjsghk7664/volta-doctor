"""Safe GV100 HBM2 PLL NDIV controller and 8-PLL 36-bit hardware clock meter.

Hardware Safety Invariants:
  - Strict PCI ID allowlist (`V100_PCI_IDS`): refuses non-V100 GV100s (Titan V, Quadro GV100, V100S).
  - PMC_BOOT_0 == 0x140000A1 canary verified before/after every MMIO phase.
  - Forbidden write-only window [0x988000, 0x98C000) strictly guarded (0x98BC98 is write-only).
  - Upward HBM2 overclocking ALWAYS requires an idle GPU (0 attached compute apps, mem <= 64 MiB, util <= 5%).
    `force_live=True` is ONLY permitted when restoring downward (`ndiv <= cur_ndiv` or stock `65`).
  - ECC health gate: refuses overclocking if volatile DBE > 0 or retired_pages.pending == Yes.
  - 16-FBPA PLL lock polling + readback verification + 8-PLL 36-bit hardware counter metering.
  - Automatic rollback to previous coefficient on lock timeout or metering mismatch (>1.5 MHz).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

from .constants import (
    CFG_PLL_LOCK,
    DRAM_CTR_BASE,
    DRAM_CTR_STRIDE,
    FBPA_CFG_BASE,
    FBPA_COEFF_BASE,
    FBPA_COUNT,
    FBPA_STRIDE,
    HBM_EXP_MAX_NDIV,
    HBM_PLL_COUNT,
    HBM_SAFE_MAX_NDIV,
    HBM_STEP_MHZ,
    HBM_STOCK_NDIV,
    HBMPLL_COEFF_MC,
)
from .utils import (
    GuardedBar0,
    discover_v100_pci,
    is_bus_err,
    norm_bdf,
    open_bar0,
    query_compute_apps,
    query_nvidia_smi,
    require_root,
)


def ndiv_to_mhz(ndiv: int) -> float:
    return round(HBM_STEP_MHZ * ndiv, 1)


def _read_dram_counter(bar0: GuardedBar0, pll_idx: int) -> int:
    hi_off = DRAM_CTR_BASE + pll_idx * DRAM_CTR_STRIDE + 0x38
    lo_off = DRAM_CTR_BASE + pll_idx * DRAM_CTR_STRIDE + 0x34
    hi0 = bar0.rd_raw(hi_off)
    lo = bar0.rd_raw(lo_off)
    hi1 = bar0.rd_raw(hi_off)
    if hi1 != hi0:
        lo = bar0.rd_raw(lo_off)
    return ((hi1 & 0xF) << 32) | lo


def meter_hbm_mhz(bar0: GuardedBar0, window_s: float = 0.25) -> Dict[str, object]:
    """Measure real HBM2 clock frequency across all 8 hardware DRAM cycle counters."""
    bar0.canary("meter_pre")
    t0 = [0.0] * HBM_PLL_COUNT
    c0 = [0] * HBM_PLL_COUNT
    for j in range(HBM_PLL_COUNT):
        a = time.perf_counter()
        c0[j] = _read_dram_counter(bar0, j)
        b = time.perf_counter()
        t0[j] = (a + b) * 0.5
    time.sleep(window_s)
    rates: List[float] = []
    for j in range(HBM_PLL_COUNT):
        a = time.perf_counter()
        c1 = _read_dram_counter(bar0, j)
        b = time.perf_counter()
        dt = ((a + b) * 0.5) - t0[j]
        cyc = (c1 - c0[j]) & ((1 << 36) - 1)
        rates.append(cyc / dt / 1e6)
    bar0.canary("meter_post")
    return {
        "mean_mhz": sum(rates) / len(rates),
        "min_mhz": min(rates),
        "max_mhz": max(rates),
        "per_pll_mhz": [round(r, 2) for r in rates],
    }


def survey_hbm_pll(bar0: GuardedBar0) -> Dict[str, object]:
    """Read and verify all 16 FBPA HBM2 PLL coefficients and lock bits."""
    bar0.canary("survey_pre")
    coeffs: List[int] = []
    locked = 0
    for i in range(FBPA_COUNT):
        cfg = bar0.rd_raw(FBPA_CFG_BASE + i * FBPA_STRIDE)
        co = bar0.rd_raw(FBPA_COEFF_BASE + i * FBPA_STRIDE)
        if is_bus_err(cfg) or is_bus_err(co):
            raise RuntimeError(f"{bar0.bdf}: bus error reading FBPA{i} cfg=0x{cfg:08X} coeff=0x{co:08X}")
        if cfg & CFG_PLL_LOCK:
            locked += 1
        coeffs.append(co)
    bar0.canary("survey_post")
    unique = sorted(set(coeffs))
    if len(unique) != 1 or locked != FBPA_COUNT:
        raise RuntimeError(
            f"{bar0.bdf}: unhealthy FBPA state locked={locked}/{FBPA_COUNT} coeffs={[hex(c) for c in unique]}"
        )
    coeff = unique[0]
    mdiv = coeff & 0xFF
    ndiv = (coeff >> 8) & 0xFF
    pldiv = (coeff >> 16) & 0x3F
    return {
        "coeff": coeff,
        "mdiv": mdiv,
        "ndiv": ndiv,
        "pldiv": pldiv,
        "target_mhz": ndiv_to_mhz(ndiv),
        "locked_count": locked,
    }


def read_hbm_status(bdf: str, window_s: float = 0.20) -> Dict[str, object]:
    """Read-only HBM2 PLL survey + hardware frequency metering for a single GV100."""
    with open_bar0(bdf, writable=False) as bar0:
        pll = survey_hbm_pll(bar0)
        mtr = meter_hbm_mhz(bar0, window_s=window_s)
        return {**pll, **mtr}


def _program_coeff(bar0: GuardedBar0, coeff: int) -> float:
    bar0.canary("prog_pre")
    t0 = time.perf_counter()
    bar0.wr(HBMPLL_COEFF_MC, coeff, "HBMPLL_COEFF_MC")
    _ = bar0.rd_raw(FBPA_COEFF_BASE)  # Flush posted PCIe write
    bar0.canary("prog_post")
    deadline = t0 + 0.5
    while True:
        locked = True
        for i in range(FBPA_COUNT):
            cfg = bar0.rd_raw(FBPA_CFG_BASE + i * FBPA_STRIDE)
            if is_bus_err(cfg) or (cfg & CFG_PLL_LOCK) == 0:
                locked = False
                break
        if locked:
            break
        if time.perf_counter() >= deadline:
            bar0.canary("lock_timeout")
            raise RuntimeError(f"{bar0.bdf}: HBM2 PLL lock timeout for coeff=0x{coeff:08X}")
        time.sleep(0.00005)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    now = survey_hbm_pll(bar0)
    if now["coeff"] != coeff:
        raise RuntimeError(f"{bar0.bdf}: readback mismatch want=0x{coeff:08X} got=0x{now['coeff']:08X}")
    return elapsed_ms


def _check_gpu_idle(bdf: str, wait_idle_sec: float) -> dict:
    deadline = time.monotonic() + max(0.0, wait_idle_sec)
    last_gpu: Optional[dict] = None
    last_apps: List[dict] = []
    while True:
        gpus = {g["bdf"]: g for g in query_nvidia_smi()}
        if bdf not in gpus:
            raise RuntimeError(f"{bdf}: GPU not found in nvidia-smi")
        g = gpus[bdf]
        apps = [a for a in query_compute_apps() if a["bdf"] == bdf]
        last_gpu, last_apps = g, apps
        if not apps and g["mem_used_mib"] <= 64 and g["util_gpu_pct"] <= 5:
            return g
        if time.monotonic() >= deadline:
            break
        time.sleep(0.35)
    assert last_gpu is not None
    raise RuntimeError(
        f"{bdf}: GPU not idle (apps={len(last_apps)}, util={last_gpu['util_gpu_pct']}%, "
        f"mem={last_gpu['mem_used_mib']} MiB) — refusing live upward HBM2 clock switch"
    )


def set_hbm_ndiv(
    bdf: str,
    ndiv: int,
    *,
    dry_run: bool = False,
    allow_experimental: bool = False,
    wait_idle_sec: float = 4.0,
    force_live: bool = False,
) -> Dict[str, object]:
    """Program HBM2 PLL NDIV on a single Tesla V100 with full safety guards and auto-rollback."""
    max_ndiv = HBM_EXP_MAX_NDIV if allow_experimental else HBM_SAFE_MAX_NDIV
    if not (HBM_STOCK_NDIV <= ndiv <= max_ndiv):
        raise ValueError(
            f"NDIV {ndiv} outside allowed range [{HBM_STOCK_NDIV}, {max_ndiv}] "
            f"({ndiv_to_mhz(HBM_STOCK_NDIV)}..{ndiv_to_mhz(max_ndiv)} MHz)"
        )
    if not dry_run:
        require_root("Programming HBM2 PLL NDIV via BAR0")

    nbdf = norm_bdf(bdf)
    pci_devs = discover_v100_pci()
    if nbdf not in pci_devs:
        raise RuntimeError(f"{nbdf}: not a supported Tesla V100 PCI device (V100S/Titan V/Quadro GV100 excluded)")

    gpus = {g["bdf"]: g for g in query_nvidia_smi()}
    if nbdf not in gpus:
        raise RuntimeError(f"{nbdf}: GPU not found in nvidia-smi")
    gpu = gpus[nbdf]
    if "V100" not in gpu["name"] or "V100S" in gpu["name"]:
        raise RuntimeError(f"{nbdf}: unsupported GPU model '{gpu['name']}' (V100S already at 1107 MHz)")
    if ndiv > HBM_STOCK_NDIV and (gpu["vol_dbe"] > 0 or gpu["ret_pending"] == "Yes"):
        raise RuntimeError(
            f"{nbdf}: refusing overclock due to unhealthy ECC (vol_dbe={gpu['vol_dbe']}, pending={gpu['ret_pending']})"
        )

    with open_bar0(nbdf, writable=not dry_run) as bar0:
        cur = survey_hbm_pll(bar0)
        if cur["mdiv"] != 2 or cur["pldiv"] != 1:
            raise RuntimeError(
                f"{nbdf}: unexpected HBM dividers mdiv={cur['mdiv']} pldiv={cur['pldiv']} (coeff=0x{cur['coeff']:08X})"
            )
        cur_ndiv = int(cur["ndiv"])
        cur_coeff = int(cur["coeff"])
        target_coeff = (cur_coeff & ~0xFF00) | ((ndiv & 0xFF) << 8)
        want_mhz = ndiv_to_mhz(ndiv)

        if target_coeff == cur_coeff:
            mtr = meter_hbm_mhz(bar0, window_s=0.20)
            return {
                "bdf": nbdf,
                "changed": False,
                "old_ndiv": cur_ndiv,
                "new_ndiv": ndiv,
                "target_mhz": want_mhz,
                "metered_mhz": round(float(mtr["mean_mhz"]), 1),
                "lock_ms": 0.0,
                "dry_run": dry_run,
            }

        # CRITICAL SAFETY RULE:
        # Never allow raising HBM2 frequency while GPU has active traffic!
        # `force_live=True` is ONLY honored when stepping DOWNWARD (emergency restore/stepdown).
        lowering_or_stock = (ndiv == HBM_STOCK_NDIV) or (ndiv < cur_ndiv)
        if not dry_run and not (force_live and lowering_or_stock):
            _check_gpu_idle(nbdf, wait_idle_sec=wait_idle_sec)

        if dry_run:
            return {
                "bdf": nbdf,
                "changed": True,
                "old_ndiv": cur_ndiv,
                "new_ndiv": ndiv,
                "target_mhz": want_mhz,
                "metered_mhz": None,
                "lock_ms": 0.0,
                "dry_run": True,
            }

        try:
            lock_ms = _program_coeff(bar0, target_coeff)
        except Exception:
            try:
                _program_coeff(bar0, cur_coeff)
            except Exception:
                pass
            raise

        mtr = meter_hbm_mhz(bar0, window_s=0.25)
        mean_mhz = float(mtr["mean_mhz"])
        max_dev = max(abs(r - want_mhz) for r in mtr["per_pll_mhz"])
        if max_dev > 1.5:
            _program_coeff(bar0, cur_coeff)
            raise RuntimeError(
                f"{nbdf}: metered {mean_mhz:.1f} MHz (max_dev={max_dev:.2f}) != target {want_mhz:.1f} MHz; rolled back"
            )
        return {
            "bdf": nbdf,
            "changed": True,
            "old_ndiv": cur_ndiv,
            "new_ndiv": ndiv,
            "target_mhz": want_mhz,
            "metered_mhz": round(mean_mhz, 1),
            "lock_ms": round(lock_ms, 2),
            "dry_run": False,
        }


def parse_hbm_conf(conf_path: Path) -> Dict[str, int]:
    """Parse `/etc/volta-doctor/hbm.conf` (`<BDF> <NDIV>` lines)."""
    if not conf_path.is_file():
        return {}
    plan: Dict[str, int] = {}
    for raw_ln in conf_path.read_text(encoding="utf-8").splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        if len(parts) >= 2 and parts[1].isdigit():
            plan[norm_bdf(parts[0])] = int(parts[1])
    return plan


def write_hbm_conf(conf_path: Path, plan: Dict[str, int], header_comments: Optional[List[str]] = None) -> None:
    conf_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Per-card verified Tesla V100 HBM2 NDIV overrides (f_hbm = 13.5 * NDIV MHz; stock = 65 -> 877.5 MHz)",
    ]
    if header_comments:
        for c in header_comments:
            lines.append(f"# {c}")
    for bdf, ndiv in sorted(plan.items()):
        lines.append(f"{norm_bdf(bdf)} {int(ndiv)}  # {ndiv_to_mhz(int(ndiv)):.1f} MHz")
    conf_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
