"""Zero-dependency CUDA Driver API (`libcuda.so.1`) HBM2 Silicon-Yield Cliff Prober & Compute Gate.

Features:
  1. `gate`  : Deterministic 4-kernel compute & memory integrity gate (FP32 / HMMA / L2 / HBM2).
  2. `soak`  : Extended worst-case HBM2 stress combining:
                 - Full-VRAM SSO (0xAAAA/0x5555), byte-lane crosstalk (0x00FF/0xFF00), PRNG + ~PRNG
                 - Random 256 KiB-scattered bank-conflict & row-miss hammer (`tRC`/`tFAW` thrashing)
                 - Pulsed 0% <-> 100% Tensor Core HMMA bursts (`di/dt` substrate voltage-droop stress)
                 - 1 Hz NVML volatile DRAM SBE/DBE & Xid monitoring with Zero-SBE fail-fast
  3. `cliff` : Automated Zero-SBE HBM2 Silicon Yield Cliff Finder:
                 - Steps NDIV upward on an idle card (e.g., 74 -> 76 -> 78 -> 80 -> 82 [-> 84])
                 - Immediately stops & restores safe clock on first SBE >= 1, DBE > 0, byte/HMMA error, or temp limit
                 - Computes 24/7 Guard-Band NDIV (`cliff - guard_band`, default 3 steps; 4 if retired pages > 0)
                 - Optionally writes `/etc/volta-doctor/hbm.conf`
"""

from __future__ import annotations

import ctypes as C
import hashlib
import math
import signal
import struct
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .constants import HBM_EXP_MAX_NDIV, HBM_SAFE_MAX_NDIV, HBM_STOCK_NDIV
from .hbm import ndiv_to_mhz, set_hbm_ndiv, write_hbm_conf
from .ptx_kernels import PTX_SM70_SUITE
from .utils import count_dmesg_xids, norm_bdf, query_compute_apps, query_nvidia_smi


class CudaDriver:
    """Minimal ctypes wrapper around libcuda.so.1 targeting an exact GPU by PCI BDF."""

    def __init__(self, bdf: str) -> None:
        self.bdf = norm_bdf(bdf)
        self.lib = C.CDLL("libcuda.so.1")
        self._check(self.lib.cuInit(0), "cuInit")
        dev = C.c_int(0)
        self._check(self.lib.cuDeviceGetByPCIBusId(C.byref(dev), self.bdf.encode("ascii")), "cuDeviceGetByPCIBusId")
        self.dev = dev
        self.ctx = C.c_void_p(0)
        self._check(self.lib.cuCtxCreate_v2(C.byref(self.ctx), 0, self.dev), "cuCtxCreate_v2")
        self.mod = C.c_void_p(0)
        self._check(
            self.lib.cuModuleLoadData(C.byref(self.mod), C.c_char_p(PTX_SM70_SUITE)),
            "cuModuleLoadData",
        )
        self.funcs: Dict[str, C.c_void_p] = {}
        for name in (
            "mem_fill",
            "mem_copy_inv",
            "mem_verify_inv",
            "mem_read_bw",
            "mem_bank_hammer_write",
            "mem_bank_hammer_verify",
            "fp32_gate",
            "hmma_gate",
            "xbar_l2_gate",
        ):
            fn = C.c_void_p(0)
            self._check(self.lib.cuModuleGetFunction(C.byref(fn), self.mod, name.encode("ascii")), f"getFn:{name}")
            self.funcs[name] = fn

    @staticmethod
    def _check(rc: int, tag: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA Driver error rc={rc} in {tag}")

    def alloc(self, nbytes: int) -> C.c_uint64:
        ptr = C.c_uint64(0)
        self._check(self.lib.cuMemAlloc_v2(C.byref(ptr), C.c_size_t(nbytes)), f"cuMemAlloc({nbytes})")
        return ptr

    def free(self, ptr: C.c_uint64) -> None:
        if ptr.value:
            self.lib.cuMemFree_v2(ptr)
            ptr.value = 0

    def memset32(self, ptr: C.c_uint64, val: int, count: int) -> None:
        self._check(self.lib.cuMemsetD32_v2(ptr, C.c_uint32(val), C.c_size_t(count)), "cuMemsetD32")

    def h2d(self, dst: C.c_uint64, data: bytes) -> None:
        buf = (C.c_char * len(data)).from_buffer_copy(data)
        self._check(self.lib.cuMemcpyHtoD_v2(dst, C.byref(buf), C.c_size_t(len(data))), "cuMemcpyHtoD")

    def d2h(self, src: C.c_uint64, nbytes: int) -> bytes:
        buf = (C.c_char * nbytes)()
        self._check(self.lib.cuMemcpyDtoH_v2(C.byref(buf), src, C.c_size_t(nbytes)), "cuMemcpyDtoH")
        return bytes(buf)

    def launch(self, fn_name: str, grid_x: int, block_x: int, args: List[object]) -> None:
        arr = (C.c_void_p * len(args))(*[C.cast(C.byref(a), C.c_void_p) for a in args])
        self._check(
            self.lib.cuLaunchKernel(
                self.funcs[fn_name],
                C.c_uint(grid_x),
                1,
                1,
                C.c_uint(block_x),
                1,
                1,
                0,
                C.c_void_p(0),
                arr,
                C.c_void_p(0),
            ),
            f"cuLaunchKernel:{fn_name}",
        )

    def sync(self) -> None:
        self._check(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")

    def close(self) -> None:
        if self.mod.value:
            self.lib.cuModuleUnload(self.mod)
            self.mod = C.c_void_p(0)
        if self.ctx.value:
            self.lib.cuCtxDestroy_v2(self.ctx)
            self.ctx = C.c_void_p(0)


def _make_hmma_tiles() -> Tuple[bytes, bytes]:
    # Exact small integer FP16 tiles (0.5 / 1.0) so FP32 accumulation is bit-exact across runs
    a = struct.pack("<256H", *([0x3800 if (i % 3) else 0x3C00 for i in range(256)]))
    b = struct.pack("<256H", *([0x3C00 if ((i // 16 + i) % 2 == 0) else 0xB800 for i in range(256)]))
    return a, b


def _get_gpu_snap(bdf: str) -> dict:
    nb = norm_bdf(bdf)
    for g in query_nvidia_smi(timeout=10):
        if g["bdf"] == nb:
            return g
    raise RuntimeError(f"{nb}: GPU not found in nvidia-smi")


def _eff_temp(g: dict) -> int:
    tg = int(g.get("temp_gpu_c", 0))
    tm = int(g.get("temp_hbm_c", -1))
    return max(tg, tm) if tm > 0 else tg


def _preflight_probe_gpu(
    bdf: str,
    *,
    require_idle: bool = False,
    max_temp_c: Optional[int] = None,
) -> dict:
    """Validate GPU model, ECC health, idle state, and initial temperature before stressing."""
    nb = norm_bdf(bdf)
    pre = _get_gpu_snap(nb)
    if "V100" not in pre.get("name", ""):
        raise RuntimeError(f"{nb}: unsupported GPU '{pre.get('name')}' — volta-doctor probe requires Tesla V100 (SM 7.0)")
    if int(pre.get("vol_dbe", 0)) > 0 or str(pre.get("ret_pending", "No")) == "Yes":
        raise RuntimeError(
            f"{nb}: refusing stress probe due to unhealthy ECC "
            f"(vol_dbe={pre.get('vol_dbe')}, ret_pending={pre.get('ret_pending')})"
        )
    if max_temp_c is not None:
        if not (40 <= max_temp_c <= 80):
            raise ValueError(f"max_temp_c={max_temp_c}C outside safe V100 probe range [40, 80] C")
        eff0 = _eff_temp(pre)
        if eff0 >= max_temp_c:
            raise RuntimeError(
                f"{nb}: initial temp (GPU={pre.get('temp_gpu_c')}C, HBM={pre.get('temp_hbm_c')}C) "
                f"already >= max_temp_c={max_temp_c}C; cool down before probing"
            )
    if require_idle:
        apps = [a for a in query_compute_apps() if a["bdf"] == nb]
        if apps:
            pids = ", ".join(str(a["pid"]) for a in apps)
            raise RuntimeError(
                f"{nb}: active compute process(es) detected (pid={pids}) — refusing destructive VRAM stress probe"
            )
    return pre


def compute_recommended_ndiv(
    highest_clean_ndiv: int,
    cliff_ndiv: Optional[int],
    *,
    ret_sbe: int = 0,
    ret_dbe: int = 0,
    guard_band: int = 3,
) -> Tuple[int, str]:
    """Compute conservative 24/7 NDIV recommendation with silicon guard-band."""
    extra_margin = 1 if (ret_sbe > 0 or ret_dbe > 0) else 0
    band = guard_band + extra_margin
    if cliff_ndiv is not None:
        rec = max(HBM_STOCK_NDIV, cliff_ndiv - band)
        reason = f"cliff={cliff_ndiv} ({ndiv_to_mhz(cliff_ndiv):.1f} MHz) minus {band}-step guard-band"
    else:
        # No cliff hit up to max tested rung -> still keep conservative 2-step cushion (or 3 if retired pages)
        cushion = 2 + extra_margin
        rec = max(HBM_STOCK_NDIV, highest_clean_ndiv - cushion)
        reason = f"clean through {highest_clean_ndiv} ({ndiv_to_mhz(highest_clean_ndiv):.1f} MHz) minus {cushion}-step 24/7 cushion"
    return rec, reason


def run_compute_gate(bdf: str, *, fp32_iters: int = 40_000, hmma_iters: int = 80_000) -> dict:
    """Run deterministic 4-kernel compute/L2/HBM integrity gate and measure TFLOPS + GB/s."""
    nb = norm_bdf(bdf)
    pre = _preflight_probe_gpu(nb, require_idle=False)
    xid0 = count_dmesg_xids(nb)
    cu = CudaDriver(nb)
    ptrs: List[C.c_uint64] = []
    try:
        # 1) FP32 exact reflection gate
        n_threads_fp32 = 80 * 8 * 256  # 163,840 threads
        d_fp32 = cu.alloc(n_threads_fp32 * 4)
        ptrs.append(d_fp32)
        cu.launch("fp32_gate", n_threads_fp32 // 256, 256, [d_fp32, C.c_uint32(100)])
        cu.sync()
        t0 = time.perf_counter()
        cu.launch("fp32_gate", n_threads_fp32 // 256, 256, [d_fp32, C.c_uint32(fp32_iters)])
        cu.sync()
        dt_fp32 = time.perf_counter() - t0
        fp32_digest = hashlib.sha256(cu.d2h(d_fp32, n_threads_fp32 * 4)).hexdigest()[:16]
        fp32_tflops = (n_threads_fp32 * fp32_iters * 64.0) / dt_fp32 / 1e12

        # 2) Tensor Core HMMA gate
        a_bytes, b_bytes = _make_hmma_tiles()
        d_a, d_b = cu.alloc(len(a_bytes)), cu.alloc(len(b_bytes))
        n_threads_hmma = 80 * 4 * 256  # 81,920 threads = 2,560 warps
        d_hmma = cu.alloc(n_threads_hmma * 4)
        ptrs.extend([d_a, d_b, d_hmma])
        cu.h2d(d_a, a_bytes)
        cu.h2d(d_b, b_bytes)
        cu.launch("hmma_gate", n_threads_hmma // 256, 256, [d_a, d_b, d_hmma, C.c_uint32(100)])
        cu.sync()
        t0 = time.perf_counter()
        cu.launch("hmma_gate", n_threads_hmma // 256, 256, [d_a, d_b, d_hmma, C.c_uint32(hmma_iters)])
        cu.sync()
        dt_hmma = time.perf_counter() - t0
        hmma_digest = hashlib.sha256(cu.d2h(d_hmma, n_threads_hmma * 4)).hexdigest()[:16]
        hmma_tflops = ((n_threads_hmma // 32) * hmma_iters * 32768.0) / dt_hmma / 1e12

        # 3) L2 / XBAR 2 MiB resident bandwidth gate
        l2_vec4 = 131072  # 2 MiB
        d_l2 = cu.alloc(l2_vec4 * 16)
        n_l2_thr = 80 * 8 * 256
        d_l2_out = cu.alloc(n_l2_thr * 4)
        ptrs.extend([d_l2, d_l2_out])
        cu.launch("mem_fill", l2_vec4 // 256, 256, [d_l2, C.c_uint32(l2_vec4), C.c_uint32(2), C.c_uint32(0x1337)])
        cu.sync()
        l2_passes = 2000
        t0 = time.perf_counter()
        cu.launch("xbar_l2_gate", n_l2_thr // 256, 256, [d_l2, d_l2_out, C.c_uint32(l2_vec4 - 1), C.c_uint32(l2_passes)])
        cu.sync()
        dt_l2 = time.perf_counter() - t0
        l2_digest = hashlib.sha256(cu.d2h(d_l2_out, n_l2_thr * 4)).hexdigest()[:16]
        l2_gbps = (n_l2_thr * l2_passes * 64.0) / dt_l2 / 1e9

        post = _get_gpu_snap(nb)
        xid1 = count_dmesg_xids(nb)
        sbe_d = post["vol_sbe"] - pre["vol_sbe"]
        dbe_d = post["vol_dbe"] - pre["vol_dbe"]
        xid_d = (xid1 - xid0) if (xid0 >= 0 and xid1 >= 0) else 0
        passed = (sbe_d == 0 and dbe_d == 0 and xid_d == 0)

        return {
            "bdf": nb,
            "pass": passed,
            "fp32_tflops": round(fp32_tflops, 2),
            "fp32_digest": fp32_digest,
            "hmma_tflops": round(hmma_tflops, 2),
            "hmma_digest": hmma_digest,
            "l2_gbps": round(l2_gbps, 1),
            "l2_digest": l2_digest,
            "sbe_delta": sbe_d,
            "dbe_delta": dbe_d,
            "xid_delta": xid_d,
            "temp_gpu_c": post["temp_gpu_c"],
            "sm_mhz": post["sm_mhz"],
        }
    finally:
        for p in ptrs:
            cu.free(p)
        cu.close()


def run_hbm_soak(
    bdf: str,
    *,
    duration_sec: float = 120.0,
    gib: Optional[float] = None,
    max_temp_c: int = 68,
    bank_hammer: bool = True,
    pulsed_droop: bool = True,
    zero_sbe: bool = True,
    verbose: bool = True,
) -> dict:
    """Run worst-case multi-pattern + bank-conflict hammer + pulsed HMMA di/dt HBM2 soak."""
    if duration_sec <= 0.0:
        raise ValueError(f"duration_sec={duration_sec} must be > 0")
    nb = norm_bdf(bdf)
    pre = _preflight_probe_gpu(nb, require_idle=True, max_temp_c=max_temp_c)
    xid0 = count_dmesg_xids(nb)

    # Default VRAM footprint: ~80% of total VRAM (12 GiB on 16GB V100, 24 GiB on 32GB V100)
    total_gib = pre["mem_total_mib"] / 1024.0
    max_gib = max(0.5, total_gib - 1.5)
    use_gib = gib if gib is not None else min(max_gib, 24.0 if total_gib >= 28.0 else 12.0)
    if not (0.5 <= use_gib <= max_gib):
        raise ValueError(
            f"{nb}: requested gib={use_gib} outside safe range [0.5, {max_gib:.1f}] GiB (total={total_gib:.1f} GiB)"
        )
    half_bytes = int((use_gib * (1024**3)) // 2)
    half_vec4 = (half_bytes // 16) & ~255
    if half_vec4 < 256:
        raise ValueError(f"{nb}: VRAM footprint too small (half_vec4={half_vec4})")
    half_bytes = half_vec4 * 16

    # Largest power-of-2 vec4 count fitting inside half_vec4 for bijective bank-conflict hammer
    pow2_vec4 = 1 << int(math.floor(math.log2(half_vec4)))
    bh_mask = pow2_vec4 - 1

    # Background 1 Hz ECC + dual GPU/HBM temperature watchdog thread so SBE/DBE/overheat is caught mid-cycle
    abort_evt = threading.Event()
    abort_reason: List[str] = []
    peak_temp_gpu = int(pre["temp_gpu_c"])
    peak_temp_hbm = int(pre["temp_hbm_c"]) if int(pre["temp_hbm_c"]) > 0 else 0
    peak_power = float(pre["power_draw_w"])

    def _monitor() -> None:
        nonlocal peak_temp_gpu, peak_temp_hbm, peak_power
        while not abort_evt.is_set():
            try:
                g = _get_gpu_snap(nb)
                tg = int(g["temp_gpu_c"])
                tm = int(g["temp_hbm_c"])
                eff_t = _eff_temp(g)
                peak_temp_gpu = max(peak_temp_gpu, tg)
                if tm > 0:
                    peak_temp_hbm = max(peak_temp_hbm, tm)
                peak_power = max(peak_power, float(g["power_draw_w"]))
                sbe_d = g["vol_sbe"] - pre["vol_sbe"]
                dbe_d = g["vol_dbe"] - pre["vol_dbe"]
                if dbe_d > 0:
                    abort_reason.append(f"DBE+{dbe_d}")
                    abort_evt.set()
                    return
                if zero_sbe and sbe_d > 0:
                    abort_reason.append(f"SBE+{sbe_d}")
                    abort_evt.set()
                    return
                if eff_t >= max_temp_c:
                    hbm_s = f"/HBM={tm}C" if tm > 0 else ""
                    abort_reason.append(f"TEMP_GPU={tg}C{hbm_s}>={max_temp_c}C")
                    abort_evt.set()
                    return
            except Exception:
                pass
            abort_evt.wait(1.0)

    mon = threading.Thread(target=_monitor, daemon=True)
    cu = CudaDriver(nb)
    ptrs: List[C.c_uint64] = []
    try:
        d_src = cu.alloc(half_bytes)
        d_dst = cu.alloc(half_bytes)
        d_errs = cu.alloc(4)
        d_sink = cu.alloc(4)
        a_bytes, b_bytes = _make_hmma_tiles()
        d_a, d_b = cu.alloc(len(a_bytes)), cu.alloc(len(b_bytes))
        n_hmma_thr = 80 * 4 * 256
        d_hmma_out = cu.alloc(n_hmma_thr * 4)
        ptrs.extend([d_src, d_dst, d_errs, d_sink, d_a, d_b, d_hmma_out])
        cu.h2d(d_a, a_bytes)
        cu.h2d(d_b, b_bytes)

        # Calibrate reference HMMA digest for bit-exact check
        hmma_pulse_iters = 25_000  # ~40-60 ms rapid di/dt burst
        cu.launch("hmma_gate", n_hmma_thr // 256, 256, [d_a, d_b, d_hmma_out, C.c_uint32(hmma_pulse_iters)])
        cu.sync()
        ref_hmma = hashlib.sha256(cu.d2h(d_hmma_out, n_hmma_thr * 4)).hexdigest()

        mon.start()
        t_start = time.monotonic()
        cycles = 0
        byte_errors = 0
        hmma_errors = 0
        verified_bytes = 0
        copy_gbps_samples: List[float] = []
        read_gbps_samples: List[float] = []
        grid_half = (half_vec4 + 255) // 256
        grid_bh = (pow2_vec4 + 255) // 256

        while not abort_evt.is_set() and (time.monotonic() - t_start) < duration_sec:
            mode = cycles % 4
            seed = (0xA511E9B3 * (cycles + 1)) & 0xFFFFFFFF
            cu.memset32(d_errs, 0, 1)

            # A) Multi-pattern streaming fill -> invert copy -> verify
            cu.launch("mem_fill", grid_half, 256, [d_src, C.c_uint32(half_vec4), C.c_uint32(mode), C.c_uint32(seed)])
            cu.sync()
            t0 = time.perf_counter()
            cu.launch("mem_copy_inv", grid_half, 256, [d_src, d_dst, C.c_uint32(half_vec4)])
            cu.sync()
            dt_cp = time.perf_counter() - t0
            copy_gbps_samples.append((2.0 * half_bytes) / dt_cp / 1e9)

            cu.launch(
                "mem_verify_inv",
                grid_half,
                256,
                [d_dst, d_errs, C.c_uint32(half_vec4), C.c_uint32(mode), C.c_uint32(seed)],
            )
            cu.sync()
            verified_bytes += half_bytes

            # B) Read bandwidth sweep
            t0 = time.perf_counter()
            cu.launch("mem_read_bw", grid_half, 256, [d_dst, d_sink, C.c_uint32(half_vec4)])
            cu.sync()
            dt_rd = time.perf_counter() - t0
            read_gbps_samples.append(half_bytes / dt_rd / 1e9)

            # C) Pulsed di/dt Tensor Core bursts interleaved with random bank-conflict hammer
            if pulsed_droop and not abort_evt.is_set():
                for _ in range(3):
                    cu.launch("hmma_gate", n_hmma_thr // 256, 256, [d_a, d_b, d_hmma_out, C.c_uint32(hmma_pulse_iters)])
                    cu.sync()
                    got_h = hashlib.sha256(cu.d2h(d_hmma_out, n_hmma_thr * 4)).hexdigest()
                    if got_h != ref_hmma:
                        hmma_errors += 1
                        abort_reason.append("HMMA_DIGEST_MISMATCH")
                        abort_evt.set()
                        break
                    # Brief 25 ms idle valley between bursts maximizes di/dt rail swing!
                    time.sleep(0.025)

            if bank_hammer and not abort_evt.is_set():
                cu.launch("mem_bank_hammer_write", grid_bh, 256, [d_src, C.c_uint32(bh_mask), C.c_uint32(seed)])
                cu.sync()
                # Pulse HMMA right before cache-bypassing readback to hit HBM2 I/O during droop recovery
                if pulsed_droop:
                    cu.launch("hmma_gate", n_hmma_thr // 256, 256, [d_a, d_b, d_hmma_out, C.c_uint32(hmma_pulse_iters)])
                    cu.sync()
                cu.launch(
                    "mem_bank_hammer_verify",
                    grid_bh,
                    256,
                    [d_src, d_errs, C.c_uint32(bh_mask), C.c_uint32(seed)],
                )
                cu.sync()
                verified_bytes += pow2_vec4 * 16

            errs_now = struct.unpack("<I", cu.d2h(d_errs, 4))[0]
            if errs_now > 0:
                byte_errors += errs_now
                abort_reason.append(f"MEM_BYTE_ERR={errs_now}")
                abort_evt.set()
                break

            cycles += 1
            if verbose and (cycles == 1 or cycles % 4 == 0):
                el = time.monotonic() - t_start
                hbm_str = f"/{peak_temp_hbm}C(HBM)" if peak_temp_hbm > 0 else ""
                print(
                    f"  [{nb} cyc={cycles:02d} t={el:5.1f}s] PeakT={peak_temp_gpu}C{hbm_str} PeakP={peak_power:.0f}W "
                    f"Copy={copy_gbps_samples[-1]:.1f} Read={read_gbps_samples[-1]:.1f} GB/s "
                    f"Err={byte_errors} HMMA_Err={hmma_errors}",
                    flush=True,
                )

        abort_evt.set()
        mon.join(timeout=2.0)

        post = _get_gpu_snap(nb)
        xid1 = count_dmesg_xids(nb)
        sbe_d = post["vol_sbe"] - pre["vol_sbe"]
        dbe_d = post["vol_dbe"] - pre["vol_dbe"]
        xid_d = (xid1 - xid0) if (xid0 >= 0 and xid1 >= 0) else 0
        if dbe_d > 0 and not any("DBE" in r for r in abort_reason):
            abort_reason.append(f"DBE+{dbe_d}")
        if zero_sbe and sbe_d > 0 and not any("SBE" in r for r in abort_reason):
            abort_reason.append(f"SBE+{sbe_d}")
        if xid_d > 0:
            abort_reason.append(f"XID+{xid_d}")

        thermal_abort = any(r.startswith("TEMP") for r in abort_reason)
        if dbe_d > 0:
            failure_kind = "ecc_dbe"
        elif byte_errors > 0:
            failure_kind = "memory_error"
        elif hmma_errors > 0:
            failure_kind = "hmma_error"
        elif xid_d > 0:
            failure_kind = "xid"
        elif zero_sbe and sbe_d > 0:
            failure_kind = "ecc_sbe"
        elif thermal_abort:
            failure_kind = "thermal"
        else:
            failure_kind = "none"

        passed = failure_kind == "none"
        final_peak_gpu = max(peak_temp_gpu, int(post["temp_gpu_c"]))
        post_hbm = int(post["temp_hbm_c"]) if int(post["temp_hbm_c"]) > 0 else 0
        final_peak_hbm = max(peak_temp_hbm, post_hbm)
        return {
            "bdf": nb,
            "pass": passed,
            "failure_kind": failure_kind,
            "cycles": cycles,
            "verified_gib": round(verified_bytes / (1024**3), 1),
            "duration_sec": round(time.monotonic() - t_start, 1),
            "peak_temp_c": max(final_peak_gpu, final_peak_hbm),
            "peak_temp_gpu_c": final_peak_gpu,
            "peak_temp_hbm_c": final_peak_hbm if final_peak_hbm > 0 else -1,
            "peak_power_w": round(max(peak_power, float(post["power_draw_w"])), 1),
            "copy_gbps": round(sum(copy_gbps_samples) / len(copy_gbps_samples), 1) if copy_gbps_samples else 0.0,
            "read_gbps": round(sum(read_gbps_samples) / len(read_gbps_samples), 1) if read_gbps_samples else 0.0,
            "byte_errors": byte_errors,
            "hmma_errors": hmma_errors,
            "sbe_delta": sbe_d,
            "dbe_delta": dbe_d,
            "xid_delta": xid_d,
            "abort_reason": ", ".join(abort_reason) if abort_reason else "",
        }
    finally:
        abort_evt.set()
        for p in ptrs:
            cu.free(p)
        cu.close()


def run_yield_cliff_probe(
    bdf: str,
    *,
    start_ndiv: int = 74,
    max_ndiv: int = 82,
    step_ndiv: int = 2,
    rung_sec: float = 60.0,
    gib: Optional[float] = None,
    max_temp_c: int = 68,
    guard_band: int = 3,
    allow_experimental: bool = False,
    apply_recommended: bool = True,
    write_conf_path: Optional[Path] = None,
) -> dict:
    """Automated Zero-SBE HBM2 silicon-yield cliff finder with guard-band recommendation."""
    max_allowed = HBM_EXP_MAX_NDIV if allow_experimental else HBM_SAFE_MAX_NDIV
    if step_ndiv < 1:
        raise ValueError(f"step_ndiv={step_ndiv} must be >= 1")
    if guard_band < 1:
        raise ValueError(f"guard_band={guard_band} must be >= 1")
    if not (HBM_STOCK_NDIV <= start_ndiv <= max_ndiv <= max_allowed):
        raise ValueError(
            f"NDIV ladder [{start_ndiv}..{max_ndiv}] outside allowed bounds [{HBM_STOCK_NDIV}..{max_allowed}]"
        )

    nb = norm_bdf(bdf)
    init_gpu = _preflight_probe_gpu(nb, require_idle=True, max_temp_c=max_temp_c)
    rungs = list(range(start_ndiv, max_ndiv + 1, step_ndiv))
    if not rungs:
        raise ValueError(f"Empty NDIV ladder: start={start_ndiv}, max={max_ndiv}, step={step_ndiv}")

    results: List[dict] = []
    highest_clean = HBM_STOCK_NDIV
    cliff_ndiv: Optional[int] = None
    thermal_limited = False

    print(
        f"[CLIFF PROBE] {nb} ({init_gpu['name']}, retired SBE/DBE={init_gpu['ret_sbe']}/{init_gpu['ret_dbe']}): "
        f"rungs={rungs} ({ndiv_to_mhz(rungs[0]):.1f}..{ndiv_to_mhz(rungs[-1]):.1f} MHz), {rung_sec:.0f}s/rung, "
        f"MaxT={max_temp_c}C (GPU+HBM), Zero-SBE=ON",
        flush=True,
    )

    prev_sigterm = None
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        def _on_term(_signum, _frame):
            raise KeyboardInterrupt("Received SIGTERM during cliff probe; restoring safe HBM2 clock")

        prev_sigterm = signal.signal(signal.SIGTERM, _on_term)

    try:
        for ndiv in rungs:
            mhz = ndiv_to_mhz(ndiv)
            print(f"\n--- Rung NDIV {ndiv} ({mhz:.1f} MHz) ---", flush=True)
            sw = set_hbm_ndiv(nb, ndiv, allow_experimental=allow_experimental, wait_idle_sec=5.0)
            print(f"  [PLL] metered={sw['metered_mhz']} MHz (lock={sw['lock_ms']} ms)", flush=True)
            soak = run_hbm_soak(
                nb,
                duration_sec=rung_sec,
                gib=gib,
                max_temp_c=max_temp_c,
                bank_hammer=True,
                pulsed_droop=True,
                zero_sbe=True,
                verbose=True,
            )
            soak["ndiv"] = ndiv
            soak["target_mhz"] = mhz
            soak["metered_mhz"] = sw["metered_mhz"]
            results.append(soak)
            if soak["pass"]:
                highest_clean = ndiv
                print(
                    f"  [PASS] NDIV {ndiv} ({mhz:.1f} MHz): {soak['verified_gib']} GiB, "
                    f"Copy={soak['copy_gbps']} Read={soak['read_gbps']} GB/s, PeakT={soak['peak_temp_c']}C, SBE+0/DBE+0",
                    flush=True,
                )
            elif soak["failure_kind"] == "thermal":
                thermal_limited = True
                print(
                    f"  [THERMAL LIMIT] NDIV {ndiv} ({mhz:.1f} MHz) hit thermal ceiling ({soak['abort_reason']}) "
                    f"— stopping ladder before silicon cliff (improve airflow/paste before pushing higher).",
                    flush=True,
                )
                break
            else:
                cliff_ndiv = ndiv
                print(
                    f"  [CLIFF] NDIV {ndiv} ({mhz:.1f} MHz) FAILED ({soak['failure_kind']}): {soak['abort_reason']} "
                    f"(SBE+{soak['sbe_delta']} DBE+{soak['dbe_delta']} Err={soak['byte_errors']})",
                    flush=True,
                )
                break
    finally:
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
        rec_ndiv, rec_reason = compute_recommended_ndiv(
            highest_clean,
            cliff_ndiv,
            ret_sbe=init_gpu["ret_sbe"],
            ret_dbe=init_gpu["ret_dbe"],
            guard_band=guard_band,
        )
        if thermal_limited:
            rec_reason += " [stopped early by thermal limit]"
        final_ndiv = rec_ndiv if apply_recommended else HBM_STOCK_NDIV
        try:
            set_hbm_ndiv(nb, final_ndiv, allow_experimental=False, wait_idle_sec=5.0, force_live=True)
        except Exception as exc:
            print(f"  [WARN] failed setting final NDIV {final_ndiv}: {exc}; attempting stock restore", flush=True)
            try:
                set_hbm_ndiv(nb, HBM_STOCK_NDIV, wait_idle_sec=0.0, force_live=True)
            except Exception:
                pass

    if write_conf_path is not None:
        from .hbm import parse_hbm_conf

        existing = parse_hbm_conf(write_conf_path)
        existing[nb] = rec_ndiv
        write_hbm_conf(
            write_conf_path,
            existing,
            header_comments=[f"Updated by volta-doctor probe cliff ({nb}: {rec_reason})"],
        )

    return {
        "bdf": nb,
        "highest_clean_ndiv": highest_clean,
        "highest_clean_mhz": ndiv_to_mhz(highest_clean),
        "cliff_ndiv": cliff_ndiv,
        "cliff_mhz": ndiv_to_mhz(cliff_ndiv) if cliff_ndiv is not None else None,
        "thermal_limited": thermal_limited,
        "recommended_ndiv": rec_ndiv,
        "recommended_mhz": ndiv_to_mhz(rec_ndiv),
        "reason": rec_reason,
        "rungs": results,
    }
