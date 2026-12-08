"""Real-time Thermal & Zero-SBE ECC Watchdog Daemon for Unlocked Tesla V100 GPUs.

Key improvements over legacy guard:
  - Self-contained: calls `volta_doctor.hbm` directly (no external binary dependency).
  - Zero-SBE default (`sbe_delta_trip=1`): catches HBM2 silicon-yield margin breaches BEFORE DBE (Xid 48).
  - Supports two ECC reactions (`--sbe-action`):
      * `restore` (default): immediately drop unlocked card back to stock 877.5 MHz + lowered PL.
      * `stepdown`: on first SBE, step HBM2 down by `--sbe-stepdown` NDIV (default 2 = -27 MHz)
                    and keep monitoring; on any subsequent SBE or DBE, hard-restore 877.5 MHz.
  - Two-stage thermal guard (applies ONLY to unlocked cards > 900 MHz):
      * Stage 1 Soft Throttle: temp >= 67 C x2 -> lower PL to 180 W (auto-recovers <= 58 C x5).
      * Stage 2 Hard Cut: temp >= 70 C x3 or >= 75 C immediately -> restore 877.5 MHz + 160 W.
"""

from __future__ import annotations

import datetime
import json
import os
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .constants import (
    GUARD_STATE_DIR,
    GUARD_STATE_FILE,
    HBM_STOCK_NDIV,
    HBM_UNLOCK_THRESHOLD_MHZ,
)
from .hbm import ndiv_to_mhz, read_hbm_status, set_hbm_ndiv
from .utils import query_nvidia_smi


@dataclass
class GuardConfig:
    poll_sec: float = 2.0
    clock_refresh_sec: float = 30.0
    unlock_threshold_mhz: float = HBM_UNLOCK_THRESHOLD_MHZ
    soft_temp_c: int = 67
    soft_hits: int = 2
    soft_clear_c: int = 58
    soft_clear_hits: int = 5
    soft_watts: float = 180.0
    hard_temp_c: int = 70
    hard_hits: int = 3
    emerg_temp_c: int = 75
    hard_watts: float = 160.0
    hard_pl_clear_c: int = 55
    hard_pl_clear_hits: int = 15
    sbe_delta_trip: int = 1
    sbe_action: str = "restore"  # "restore" or "stepdown"
    sbe_stepdown_ndiv: int = 2
    dry_run: bool = False


class GuardEngine:
    """Testable pure state machine for per-GPU Thermal & ECC protection."""

    def __init__(
        self,
        cfg: GuardConfig,
        *,
        set_pl_fn: Callable[[int, float, float, float, bool], float],
        set_ndiv_fn: Callable[[str, int, bool], Optional[float]],
        log_fn: Callable[[str], None],
    ) -> None:
        self.cfg = cfg
        self.set_pl = set_pl_fn
        self.set_ndiv = set_ndiv_fn
        self.log = log_fn
        self.cards: Dict[str, dict] = {}
        self.hbm_ndiv: Dict[str, int] = {}
        self.hbm_mhz: Dict[str, float] = {}

    def update_clocks(self, ndivs: Dict[str, int], mhzs: Dict[str, float]) -> None:
        self.hbm_ndiv.update(ndivs)
        self.hbm_mhz.update(mhzs)

    def is_unlocked(self, bdf: str) -> bool:
        return self.hbm_mhz.get(bdf, 0.0) > self.cfg.unlock_threshold_mhz

    def step(self, gpus: List[dict]) -> List[str]:
        """Process one telemetry snapshot and return list of action tags taken."""
        actions: List[str] = []
        for g in gpus:
            bdf = g["bdf"]
            st = self.cards.get(bdf)
            if st is None:
                st = {
                    "index": g["index"],
                    "baseline_pl": g["power_limit_w"] if g["power_limit_w"] >= g["power_min_w"] else g["power_max_w"],
                    "baseline_sbe": g["vol_sbe"],
                    "state": "OK",
                    "soft_hits": 0,
                    "soft_clear_hits": 0,
                    "hard_hits": 0,
                    "hard_pl_clear_hits": 0,
                    "stepdowns": 0,
                    "trip_reason": "",
                    "trip_type": "",
                    "pl_lowered": False,
                }
                self.cards[bdf] = st
                mode_s = "ARMED(unlocked)" if self.is_unlocked(bdf) else "STOCK(idle)"
                self.log(
                    f"tracking GPU {g['index']} ({bdf}): {mode_s} temp={g['temp_gpu_c']}C "
                    f"pl={st['baseline_pl']:.0f}W hbm={self.hbm_mhz.get(bdf, 0.0):.1f}MHz "
                    f"sbe={g['vol_sbe']} dbe={g['vol_dbe']}"
                )

            st["index"] = g["index"]
            st["temp"] = g["temp_gpu_c"]
            st["power_draw"] = g["power_draw_w"]
            st["power_limit"] = g["power_limit_w"]
            st["sbe"] = g["vol_sbe"]
            st["dbe"] = g["vol_dbe"]

            if st["state"] == "TRIPPED_ECC":
                continue

            unlocked = self.is_unlocked(bdf)
            sbe_delta = g["vol_sbe"] - st["baseline_sbe"]
            has_dbe = g["vol_dbe"] > 0
            has_sbe = sbe_delta >= self.cfg.sbe_delta_trip

            # 1) ECC protection (highest priority)
            if has_dbe or has_sbe:
                parts = []
                if has_dbe:
                    parts.append(f"DBE={g['vol_dbe']}")
                if has_sbe:
                    parts.append(f"SBE+{sbe_delta}")
                reason = ",".join(parts)

                if unlocked:
                    cur_ndiv = self.hbm_ndiv.get(bdf, HBM_STOCK_NDIV)
                    # Optional first-SBE step-down (only if no DBE, action==stepdown, and first stepdown)
                    if (
                        not has_dbe
                        and self.cfg.sbe_action == "stepdown"
                        and st["stepdowns"] == 0
                        and cur_ndiv - self.cfg.sbe_stepdown_ndiv > HBM_STOCK_NDIV
                    ):
                        next_ndiv = cur_ndiv - self.cfg.sbe_stepdown_ndiv
                        self.log(
                            f"SBE STEPDOWN GPU {g['index']} ({bdf}): {reason} -> "
                            f"NDIV {cur_ndiv} -> {next_ndiv} ({ndiv_to_mhz(next_ndiv):.1f} MHz)"
                        )
                        new_mhz = self.set_ndiv(bdf, next_ndiv, self.cfg.dry_run)
                        self.hbm_ndiv[bdf] = next_ndiv
                        self.hbm_mhz[bdf] = new_mhz if new_mhz is not None else ndiv_to_mhz(next_ndiv)
                        st["stepdowns"] += 1
                        st["baseline_sbe"] = g["vol_sbe"]
                        st["trip_reason"] = f"STEPDOWN({reason})"
                        actions.append(f"{bdf}:SBE_STEPDOWN:{next_ndiv}")
                        continue

                    self.log(
                        f"HARD ECC TRIP GPU {g['index']} ({bdf}, {self.hbm_mhz.get(bdf, 0.0):.1f}MHz): "
                        f"{reason} -> PL={self.cfg.hard_watts:.0f}W & restore stock 877.5 MHz"
                    )
                    self.set_pl(g["index"], self.cfg.hard_watts, g["power_min_w"], g["power_max_w"], self.cfg.dry_run)
                    st["pl_lowered"] = True
                    new_mhz = self.set_ndiv(bdf, HBM_STOCK_NDIV, self.cfg.dry_run)
                    self.hbm_ndiv[bdf] = HBM_STOCK_NDIV
                    self.hbm_mhz[bdf] = new_mhz if new_mhz is not None else ndiv_to_mhz(HBM_STOCK_NDIV)
                    st["state"] = "TRIPPED_ECC"
                    st["trip_type"] = "ecc"
                    st["trip_reason"] = reason
                    st["soft_hits"] = 0
                    st["hard_hits"] = 0
                    actions.append(f"{bdf}:HARD_ECC_TRIP")
                else:
                    self.log(f"ECC WARN GPU {g['index']} ({bdf}, stock): {reason}")
                    st["baseline_sbe"] = g["vol_sbe"]
                    if has_dbe:
                        st["trip_reason"] = f"STOCK_{reason}"
                    actions.append(f"{bdf}:STOCK_ECC_WARN")
                continue

            # 2) Post-thermal-trip cooldown / re-arm handling
            if st["state"] == "TRIPPED_TEMP":
                if unlocked:
                    self.log(f"RE-ARM GPU {g['index']} ({bdf}): operator re-unlocked HBM ({self.hbm_mhz.get(bdf, 0.0):.1f}MHz)")
                    st["state"] = "OK"
                    st["trip_reason"] = ""
                    st["trip_type"] = ""
                    st["hard_hits"] = 0
                    st["soft_hits"] = 0
                    actions.append(f"{bdf}:REARM")
                elif st["pl_lowered"]:
                    if g["temp_gpu_c"] <= self.cfg.hard_pl_clear_c:
                        st["hard_pl_clear_hits"] += 1
                        if st["hard_pl_clear_hits"] >= self.cfg.hard_pl_clear_hits:
                            self.log(
                                f"THERMAL COOLDOWN GPU {g['index']} ({bdf}): temp={g['temp_gpu_c']}C "
                                f"-> restoring PL={st['baseline_pl']:.0f}W (HBM stays stock 877.5 MHz)"
                            )
                            self.set_pl(
                                g["index"], st["baseline_pl"], g["power_min_w"], g["power_max_w"], self.cfg.dry_run
                            )
                            st["pl_lowered"] = False
                            st["hard_pl_clear_hits"] = 0
                            actions.append(f"{bdf}:THERMAL_PL_RESTORE")
                    else:
                        st["hard_pl_clear_hits"] = 0
                continue

            # 3) If stock clock, clear any leftover soft throttle and skip thermal throttling
            if not unlocked:
                if st["state"] == "SOFT_THROTTLE":
                    self.log(f"STOCK RESTORED GPU {g['index']} ({bdf}): clearing SOFT_THROTTLE -> PL={st['baseline_pl']:.0f}W")
                    self.set_pl(g["index"], st["baseline_pl"], g["power_min_w"], g["power_max_w"], self.cfg.dry_run)
                    st["state"] = "OK"
                    st["pl_lowered"] = False
                    st["soft_hits"] = 0
                    st["soft_clear_hits"] = 0
                    actions.append(f"{bdf}:SOFT_CLEAR_STOCK")
                continue

            # 4) Unlocked thermal checks (Stage 2 hard cut takes precedence over Stage 1 soft throttle)
            temp = g["temp_gpu_c"]
            if temp >= self.cfg.emerg_temp_c:
                st["hard_hits"] = self.cfg.hard_hits
            elif temp >= self.cfg.hard_temp_c:
                st["hard_hits"] += 1
            else:
                st["hard_hits"] = 0

            if st["hard_hits"] >= self.cfg.hard_hits:
                reason = f"TEMP={temp}C(hits={st['hard_hits']})"
                self.log(
                    f"HARD THERMAL TRIP GPU {g['index']} ({bdf}, {self.hbm_mhz.get(bdf, 0.0):.1f}MHz): "
                    f"{reason} -> PL={self.cfg.hard_watts:.0f}W & restore stock 877.5 MHz"
                )
                self.set_pl(g["index"], self.cfg.hard_watts, g["power_min_w"], g["power_max_w"], self.cfg.dry_run)
                st["pl_lowered"] = True
                new_mhz = self.set_ndiv(bdf, HBM_STOCK_NDIV, self.cfg.dry_run)
                self.hbm_ndiv[bdf] = HBM_STOCK_NDIV
                self.hbm_mhz[bdf] = new_mhz if new_mhz is not None else ndiv_to_mhz(HBM_STOCK_NDIV)
                st["state"] = "TRIPPED_TEMP"
                st["trip_type"] = "thermal"
                st["trip_reason"] = reason
                st["hard_hits"] = 0
                st["soft_hits"] = 0
                st["hard_pl_clear_hits"] = 0
                actions.append(f"{bdf}:HARD_THERMAL_TRIP")
                continue

            if st["state"] == "OK":
                if temp >= self.cfg.soft_temp_c:
                    st["soft_hits"] += 1
                    if st["soft_hits"] >= self.cfg.soft_hits:
                        self.log(
                            f"SOFT THROTTLE GPU {g['index']} ({bdf}, {self.hbm_mhz.get(bdf, 0.0):.1f}MHz): "
                            f"temp={temp}C -> PL={self.cfg.soft_watts:.0f}W"
                        )
                        self.set_pl(g["index"], self.cfg.soft_watts, g["power_min_w"], g["power_max_w"], self.cfg.dry_run)
                        st["state"] = "SOFT_THROTTLE"
                        st["pl_lowered"] = True
                        st["soft_clear_hits"] = 0
                        actions.append(f"{bdf}:SOFT_THROTTLE")
                else:
                    st["soft_hits"] = 0
            elif st["state"] == "SOFT_THROTTLE":
                if temp <= self.cfg.soft_clear_c:
                    st["soft_clear_hits"] += 1
                    if st["soft_clear_hits"] >= self.cfg.soft_clear_hits:
                        self.log(
                            f"SOFT CLEAR GPU {g['index']} ({bdf}): temp={temp}C -> restoring PL={st['baseline_pl']:.0f}W"
                        )
                        self.set_pl(g["index"], st["baseline_pl"], g["power_min_w"], g["power_max_w"], self.cfg.dry_run)
                        st["state"] = "OK"
                        st["pl_lowered"] = False
                        st["soft_hits"] = 0
                        st["soft_clear_hits"] = 0
                        actions.append(f"{bdf}:SOFT_CLEAR")
                else:
                    st["soft_clear_hits"] = 0

        return actions

    def snapshot(self) -> dict:
        return {
            "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "thresholds": {
                "unlock_threshold_mhz": self.cfg.unlock_threshold_mhz,
                "soft_temp_c": self.cfg.soft_temp_c,
                "soft_clear_c": self.cfg.soft_clear_c,
                "soft_watts": self.cfg.soft_watts,
                "hard_temp_c": self.cfg.hard_temp_c,
                "hard_hits": self.cfg.hard_hits,
                "emerg_temp_c": self.cfg.emerg_temp_c,
                "hard_watts": self.cfg.hard_watts,
                "sbe_delta_trip": self.cfg.sbe_delta_trip,
                "sbe_action": self.cfg.sbe_action,
                "sbe_stepdown_ndiv": self.cfg.sbe_stepdown_ndiv,
            },
            "cards": {
                bdf: {
                    **st,
                    "hbm_ndiv": self.hbm_ndiv.get(bdf),
                    "metered_hbm_mhz": self.hbm_mhz.get(bdf),
                    "unlocked": self.is_unlocked(bdf),
                }
                for bdf, st in sorted(self.cards.items())
            },
        }


def _live_set_pl(idx: int, watts: float, min_w: float, max_w: float, dry_run: bool) -> float:
    target = max(min_w, min(max_w, float(watts)))
    if dry_run:
        return target
    subprocess.run(["nvidia-smi", "-i", str(idx), "-pl", f"{target:.0f}"], capture_output=True, text=True, timeout=10, check=False)
    return target


def _live_set_ndiv(bdf: str, ndiv: int, dry_run: bool) -> Optional[float]:
    res = set_hbm_ndiv(bdf, ndiv, dry_run=dry_run, wait_idle_sec=0.0, force_live=True)
    return float(res["metered_mhz"]) if res.get("metered_mhz") is not None else ndiv_to_mhz(ndiv)


def _refresh_live_clocks(gpus: List[dict]) -> tuple[Dict[str, int], Dict[str, float]]:
    ndivs: Dict[str, int] = {}
    mhzs: Dict[str, float] = {}
    for g in gpus:
        bdf = g["bdf"]
        try:
            st = read_hbm_status(bdf, window_s=0.12)
            ndivs[bdf] = int(st["ndiv"])
            mhzs[bdf] = round(float(st["mean_mhz"]), 1)
        except Exception:
            mhzs[bdf] = float(g.get("mem_mhz", 877.5))
    return ndivs, mhzs


def run_guard_daemon(cfg: GuardConfig, *, once: bool = False, state_file: Path = GUARD_STATE_FILE) -> int:
    stop = False

    def _sig(signum, _frame):
        nonlocal stop
        _log(f"received signal {signum}, shutting down cleanly")
        stop = True

    def _log(msg: str) -> None:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{ts}] volta-doctor-guard: {msg}", flush=True)

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    engine = GuardEngine(cfg, set_pl_fn=_live_set_pl, set_ndiv_fn=_live_set_ndiv, log_fn=_log)
    last_clk = 0.0

    _log(
        f"started (poll={cfg.poll_sec}s, sbe_trip={cfg.sbe_delta_trip}, sbe_action={cfg.sbe_action}, "
        f"soft>={cfg.soft_temp_c}C->{cfg.soft_watts:.0f}W, hard>={cfg.hard_temp_c}Cx{cfg.hard_hits}/"
        f"emerg>={cfg.emerg_temp_c}C, dry_run={cfg.dry_run})"
    )

    while not stop:
        try:
            gpus = [g for g in query_nvidia_smi(timeout=10) if "V100" in g["name"] and "V100S" not in g["name"]]
        except Exception as exc:
            _log(f"WARN nvidia-smi query failed: {exc}")
            if once:
                return 1
            time.sleep(cfg.poll_sec)
            continue

        now = time.monotonic()
        if now - last_clk >= cfg.clock_refresh_sec or last_clk == 0.0:
            ndivs, mhzs = _refresh_live_clocks(gpus)
            engine.update_clocks(ndivs, mhzs)
            last_clk = now

        engine.step(gpus)

        try:
            state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(engine.snapshot(), indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, state_file)
        except Exception as exc:
            _log(f"WARN failed writing state file: {exc}")

        if once:
            break
        time.sleep(cfg.poll_sec)
    return 0
