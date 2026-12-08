"""Shared system, PCI, nvidia-smi, and guarded BAR0 MMIO helpers."""

from __future__ import annotations

import contextlib
import mmap
import os
import re
import struct
import subprocess
from typing import Dict, Iterator, List, Optional

from .constants import (
    ALLOWED_BAR0_WRITE_OFFSETS,
    BAR0_LEN,
    BOOT0_GV100,
    BOOT0_OFF,
    FORBIDDEN_READ_END,
    FORBIDDEN_READ_START,
    V100_PCI_IDS,
)


def norm_bdf(raw: str) -> str:
    """Normalize a PCI BDF into lowercase '0000:bb:dd.f' form."""
    s = raw.strip().lower()
    if s.startswith("00000000:"):
        s = "0000:" + s[len("00000000:") :]
    elif re.match(r"^[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]$", s):
        s = "0000:" + s
    return s


def parse_int(val: str, default: int = 0) -> int:
    m = re.search(r"-?\d+", val or "")
    return int(m.group(0)) if m else default


def parse_float(val: str, default: float = 0.0) -> float:
    m = re.search(r"-?\d+(?:\.\d+)?", val or "")
    return float(m.group(0)) if m else default


def is_bus_err(val: int) -> bool:
    return val == 0xFFFFFFFF or (val & 0xFFF00000) == 0xBAD00000


def require_root(action: str) -> None:
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        raise PermissionError(f"{action} requires root privileges (run with sudo).")


def discover_v100_pci() -> Dict[str, Dict[str, str]]:
    """Return {bdf: {'pci_id': ..., 'model': ..., 'desc': ...}} for all Tesla V100 GPUs via lspci."""
    out = subprocess.check_output(["lspci", "-Dnn"], text=True, timeout=10)
    found: Dict[str, Dict[str, str]] = {}
    for ln in out.splitlines():
        low = ln.lower()
        for pid, model in V100_PCI_IDS.items():
            if pid in low:
                bdf = norm_bdf(ln.split()[0])
                found[bdf] = {"pci_id": pid, "model": model, "desc": ln.strip()}
                break
    return dict(sorted(found.items()))


def query_nvidia_smi(timeout: int = 20) -> List[dict]:
    """Query comprehensive per-GPU telemetry from nvidia-smi."""
    fields = [
        "index",
        "pci.bus_id",
        "name",
        "serial",
        "uuid",
        "vbios_version",
        "compute_mode",
        "persistence_mode",
        "power.draw",
        "power.limit",
        "power.default_limit",
        "power.min_limit",
        "power.max_limit",
        "clocks.current.sm",
        "clocks.max.sm",
        "clocks.applications.graphics",
        "clocks.current.memory",
        "clocks.max.memory",
        "temperature.gpu",
        "temperature.memory",
        "utilization.gpu",
        "memory.used",
        "memory.total",
        "ecc.mode.current",
        "ecc.errors.corrected.volatile.total",
        "ecc.errors.uncorrected.volatile.total",
        "ecc.errors.corrected.aggregate.total",
        "ecc.errors.uncorrected.aggregate.total",
        "retired_pages.sbe",
        "retired_pages.dbe",
        "retired_pages.pending",
        "pcie.link.gen.current",
        "pcie.link.gen.max",
        "pcie.link.width.current",
        "pcie.link.width.max",
        "clocks_throttle_reasons.sw_power_cap",
        "clocks_throttle_reasons.hw_thermal_slowdown",
    ]
    cp = subprocess.run(
        ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    rows: List[dict] = []
    for ln in cp.stdout.splitlines():
        if not ln.strip():
            continue
        p = [x.strip() for x in ln.split(",")]
        if len(p) < len(fields):
            continue
        rows.append(
            {
                "index": parse_int(p[0]),
                "bdf": norm_bdf(p[1]),
                "name": p[2],
                "serial": p[3],
                "uuid": p[4],
                "vbios_version": p[5].upper(),
                "compute_mode": p[6],
                "persistence_mode": p[7],
                "power_draw_w": parse_float(p[8]),
                "power_limit_w": parse_float(p[9]),
                "power_default_w": parse_float(p[10]),
                "power_min_w": parse_float(p[11], 100.0),
                "power_max_w": parse_float(p[12], 300.0),
                "sm_mhz": parse_int(p[13]),
                "sm_max_mhz": parse_int(p[14]),
                "sm_app_mhz": parse_int(p[15]),
                "mem_mhz": parse_int(p[16]),
                "mem_max_mhz": parse_int(p[17]),
                "temp_gpu_c": parse_int(p[18]),
                "temp_hbm_c": parse_int(p[19], -1),
                "util_gpu_pct": parse_int(p[20]),
                "mem_used_mib": parse_int(p[21]),
                "mem_total_mib": parse_int(p[22]),
                "ecc_mode": p[23],
                "vol_sbe": parse_int(p[24]),
                "vol_dbe": parse_int(p[25]),
                "agg_sbe": parse_int(p[26]),
                "agg_dbe": parse_int(p[27]),
                "ret_sbe": parse_int(p[28]),
                "ret_dbe": parse_int(p[29]),
                "ret_pending": p[30],
                "pcie_gen": parse_int(p[31]),
                "pcie_gen_max": parse_int(p[32]),
                "pcie_width": parse_int(p[33]),
                "pcie_width_max": parse_int(p[34]),
                "throttle_sw_power": p[35] == "Active",
                "throttle_hw_thermal": p[36] == "Active",
            }
        )
    return rows


def query_compute_apps(timeout: int = 10) -> List[dict]:
    cp = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_bus_id,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    apps: List[dict] = []
    if cp.returncode != 0:
        return apps
    for ln in cp.stdout.splitlines():
        if not ln.strip():
            continue
        p = [x.strip() for x in ln.split(",")]
        if len(p) >= 4:
            apps.append(
                {
                    "pid": parse_int(p[0]),
                    "bdf": norm_bdf(p[1]),
                    "process_name": p[2],
                    "used_mib": parse_int(p[3]),
                }
            )
    return apps


def count_dmesg_xids(bdf: Optional[str] = None) -> int:
    try:
        cp = subprocess.run(["dmesg"], capture_output=True, text=True, timeout=5, check=False)
        if cp.returncode != 0:
            return -1
        tag = f"PCI:{norm_bdf(bdf)[:-2]}" if bdf else None
        cnt = 0
        for ln in cp.stdout.splitlines():
            if "NVRM: Xid" in ln:
                if tag is None or tag in ln.lower():
                    cnt += 1
        return cnt
    except Exception:
        return -1


class GuardedBar0:
    """Safe GV100 BAR0 MMIO wrapper enforcing PMC_BOOT_0 canary & forbidden-window protection."""

    def __init__(self, bdf: str, mm: mmap.mmap, writable: bool) -> None:
        self.bdf = norm_bdf(bdf)
        self._mm = mm
        self.writable = writable

    def rd_raw(self, off: int) -> int:
        if FORBIDDEN_READ_START <= off < FORBIDDEN_READ_END:
            raise RuntimeError(
                f"{self.bdf}: refusing read in GV100 forbidden write-only window 0x{off:06X}"
            )
        if off < 0 or off + 4 > BAR0_LEN:
            raise ValueError(f"{self.bdf}: BAR0 offset out of range 0x{off:06X}")
        return struct.unpack_from("<I", self._mm, off)[0]

    def canary(self, tag: str = "") -> None:
        b0 = self.rd_raw(BOOT0_OFF)
        if b0 != BOOT0_GV100:
            raise RuntimeError(
                f"{self.bdf}: PMC_BOOT_0 canary mismatch ({tag}): got 0x{b0:08X}, expected 0x{BOOT0_GV100:08X}"
            )

    def rd(self, off: int, name: str = "") -> int:
        self.canary(f"pre:{name or hex(off)}")
        val = self.rd_raw(off)
        self.canary(f"post:{name or hex(off)}")
        return val

    def wr(self, off: int, val: int, name: str = "") -> None:
        if not self.writable:
            raise RuntimeError(f"{self.bdf}: write attempted on read-only BAR0 mapping ({name or hex(off)})")
        if off not in ALLOWED_BAR0_WRITE_OFFSETS:
            raise RuntimeError(
                f"{self.bdf}: refusing BAR0 write to non-whitelisted offset 0x{off:06X} ({name or 'unknown'})"
            )
        if off < 0 or off + 4 > BAR0_LEN:
            raise ValueError(f"{self.bdf}: BAR0 write offset out of range 0x{off:06X}")
        self.canary(f"pre-wr:{name or hex(off)}")
        struct.pack_into("<I", self._mm, off, val & 0xFFFFFFFF)
        self.canary(f"post-wr:{name or hex(off)}")

    def read_slice(self, off: int, length: int) -> bytes:
        if off < 0 or off + length > BAR0_LEN or length % 4 != 0:
            raise ValueError(f"{self.bdf}: invalid BAR0 slice 0x{off:06X} len={length}")
        if not (off + length <= FORBIDDEN_READ_START or off >= FORBIDDEN_READ_END):
            raise RuntimeError(f"{self.bdf}: slice overlaps GV100 forbidden window")
        self.canary("pre-slice")
        words = struct.unpack_from(f"<{length // 4}I", self._mm, off)
        raw = struct.pack(f"<{length // 4}I", *words)
        self.canary("post-slice")
        return raw


@contextlib.contextmanager
def open_bar0(bdf: str, writable: bool = False) -> Iterator[GuardedBar0]:
    nbdf = norm_bdf(bdf)
    path = f"/sys/bus/pci/devices/{nbdf}/resource0"
    flags = (os.O_RDWR if writable else os.O_RDONLY) | getattr(os, "O_SYNC", 0)
    prot = (mmap.PROT_READ | mmap.PROT_WRITE) if writable else mmap.PROT_READ
    fd = os.open(path, flags)
    try:
        mm = mmap.mmap(fd, BAR0_LEN, mmap.MAP_SHARED, prot)
    finally:
        os.close(fd)
    try:
        bar0 = GuardedBar0(nbdf, mm, writable=writable)
        bar0.canary("open")
        yield bar0
    finally:
        mm.close()
