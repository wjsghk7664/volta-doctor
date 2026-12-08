"""Unified command-line interface for volta-doctor."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

from . import __version__
from .check import format_report_markdown, format_report_text, run_diagnostics
from .constants import (
    GUARD_STATE_FILE,
    HBM_CONF_PATH,
    HBM_EXP_MAX_NDIV,
    HBM_SAFE_MAX_NDIV,
    HBM_STOCK_NDIV,
    MAX_EXTREME_PL_SXM2_W,
    MAX_SAFE_PL_PCIE_W,
    MAX_SAFE_PL_SXM2_W,
    NAFLL_CONF_PATH,
    VBIOS_CONF_PATH,
    VBIOS_STOCK_CEIL_MHZ,
    VFE_PRESETS_4F,
)
from .guard import GuardConfig, run_guard_daemon
from .hbm import ndiv_to_mhz, parse_hbm_conf, set_hbm_ndiv
from .installer import install_services, uninstall_services
from .nafll import parse_nafll_conf, restore_nafll, set_nafll_dividers
from .probe import run_compute_gate, run_hbm_soak, run_yield_cliff_probe
from .utils import discover_v100_pci, norm_bdf, query_nvidia_smi, require_root
from .vbios import VbiosPlanEntry, apply_vbios_plan, read_vbios_conf


def _apply_app_clocks(cards: Optional[List[str]], *, reset: bool = False, dry_run: bool = False) -> int:
    if not dry_run:
        require_root("Setting NVIDIA application clocks")
    want = {norm_bdf(c) for c in cards} if cards else None
    gpus = [g for g in query_nvidia_smi() if "V100" in g["name"]]
    for g in gpus:
        if want and g["bdf"] not in want:
            continue
        if reset:
            cmd = ["nvidia-smi", "-i", g["bdf"], "-rac"]
        else:
            if not dry_run:
                subprocess.run(["nvidia-smi", "-i", g["bdf"], "-pm", "1"], capture_output=True, check=False)
            cmd = ["nvidia-smi", "-i", g["bdf"], "-ac", f"{g['mem_max_mhz']},{g['sm_max_mhz']}"]
        if dry_run:
            print(f"[DRY-RUN] {' '.join(cmd)}")
        else:
            cp = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if cp.returncode != 0:
                print(f"[WARN] {g['bdf']}: {' '.join(cmd)} failed: {cp.stderr.strip()}", file=sys.stderr)
            else:
                label = "reset" if reset else f"{g['mem_max_mhz']},{g['sm_max_mhz']} MHz"
                print(f"[OK] {g['bdf']}: app-clock -> {label}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    report = run_diagnostics(cards=args.card or None, read_bar0=not args.no_bar0, redact=args.redact)
    if args.json:
        text = json.dumps(report, indent=2)
    elif args.markdown:
        text = format_report_markdown(report)
    else:
        text = format_report_text(report)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"Wrote diagnostic report -> {args.out}")
    else:
        print(text)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    report = run_diagnostics(cards=args.card or None, read_bar0=not args.no_bar0, redact=args.redact)
    print(format_report_text(report))
    if GUARD_STATE_FILE.is_file():
        gs = json.loads(GUARD_STATE_FILE.read_text(encoding="utf-8"))
        thr = gs.get("thresholds", {})
        print(
            f"\nGuard daemon: updated={gs.get('updated_at')} | "
            f"sbe_trip={thr.get('sbe_delta_trip')} ({thr.get('sbe_action')}) | "
            f"soft>={thr.get('soft_temp_c')}C hard>={thr.get('hard_temp_c')}C"
        )
        for bdf, c in gs.get("cards", {}).items():
            print(
                f"  {bdf}: state={c.get('state')} hbm={c.get('metered_hbm_mhz')}MHz "
                f"pl={c.get('power_limit')}W sbe={c.get('sbe')} dbe={c.get('dbe')} "
                f"reason={c.get('trip_reason') or '-'}"
            )
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    if args.probe_mode == "gate":
        targets = [norm_bdf(c) for c in args.card] if args.card else [g["bdf"] for g in query_nvidia_smi() if "V100" in g["name"]]
        out = []
        all_ok = True
        for bdf in targets:
            res = run_compute_gate(bdf)
            out.append(res)
            all_ok = all_ok and res["pass"]
            print(
                f"[{'PASS' if res['pass'] else 'FAIL'}] {bdf} | FP32={res['fp32_tflops']} TF ({res['fp32_digest']}) | "
                f"HMMA={res['hmma_tflops']} TF ({res['hmma_digest']}) | L2={res['l2_gbps']} GB/s ({res['l2_digest']}) | "
                f"SM={res['sm_mhz']} MHz T={res['temp_gpu_c']}C SBE+{res['sbe_delta']} DBE+{res['dbe_delta']} Xid+{res['xid_delta']}"
            )
        if args.json:
            print(json.dumps(out, indent=2))
        return 0 if all_ok else 1

    if args.probe_mode == "soak":
        if not args.card:
            print("ERROR: `probe soak` requires at least one --card <BDF>", file=sys.stderr)
            return 2
        all_ok = True
        out = []
        for c in args.card:
            res = run_hbm_soak(
                c,
                duration_sec=args.duration,
                gib=args.gib,
                max_temp_c=args.max_temp,
                bank_hammer=not args.no_bank_hammer,
                pulsed_droop=not args.no_pulsed_droop,
                zero_sbe=not args.allow_sbe,
            )
            out.append(res)
            all_ok = all_ok and res["pass"]
            print(
                f"[{'PASS' if res['pass'] else 'FAIL'}] {res['bdf']} | {res['cycles']} cyc ({res['verified_gib']} GiB, {res['duration_sec']}s) | "
                f"Copy={res['copy_gbps']} Read={res['read_gbps']} GB/s | PeakT={res['peak_temp_c']}C PeakP={res['peak_power_w']}W | "
                f"Err={res['byte_errors']} HMMA={res['hmma_errors']} SBE+{res['sbe_delta']} DBE+{res['dbe_delta']} {res['abort_reason']}"
            )
        if args.json:
            print(json.dumps(out, indent=2))
        return 0 if all_ok else 1

    if args.probe_mode == "cliff":
        if not args.card:
            print("ERROR: `probe cliff` requires --card <BDF>", file=sys.stderr)
            return 2
        if args.max_ndiv > HBM_EXP_MAX_NDIV:
            print(
                f"ERROR: --max-ndiv {args.max_ndiv} exceeds hard ceiling {HBM_EXP_MAX_NDIV} "
                f"({ndiv_to_mhz(HBM_EXP_MAX_NDIV):.1f} MHz)",
                file=sys.stderr,
            )
            return 2
        if args.max_ndiv > HBM_SAFE_MAX_NDIV and not args.i_understand_risk:
            print(
                f"ERROR: --max-ndiv > {HBM_SAFE_MAX_NDIV} ({ndiv_to_mhz(HBM_SAFE_MAX_NDIV):.1f} MHz) "
                "requires --i-understand-risk",
                file=sys.stderr,
            )
            return 2
        out = []
        for c in args.card:
            res = run_yield_cliff_probe(
                c,
                start_ndiv=args.start_ndiv,
                max_ndiv=args.max_ndiv,
                step_ndiv=args.step_ndiv,
                rung_sec=args.duration,
                gib=args.gib,
                max_temp_c=args.max_temp,
                guard_band=args.guard_band,
                allow_experimental=args.i_understand_risk,
                apply_recommended=not args.restore_stock,
                write_conf_path=Path(args.conf) if args.write_conf else None,
            )
            out.append(res)
            print(
                f"\n[RESULT] {res['bdf']}: highest_clean=NDIV {res['highest_clean_ndiv']} ({res['highest_clean_mhz']} MHz) | "
                f"cliff={res['cliff_ndiv']} | RECOMMENDED 24/7 = NDIV {res['recommended_ndiv']} ({res['recommended_mhz']} MHz) — {res['reason']}"
            )
        if args.json:
            print(json.dumps(out, indent=2))
        return 0

    return 2


def cmd_apply(args: argparse.Namespace) -> int:
    target = args.target

    if target in ("vbios", "all"):
        devs = discover_v100_pci()
        if args.card:
            entries = [
                VbiosPlanEntry(
                    bdf=norm_bdf(c),
                    clock_mhz=args.clock,
                    pl_w=args.pl,
                    vfe_preset=args.vfe,
                    allow_high_power=args.allow_high_power and args.i_understand_risk,
                    allow_extreme=args.i_understand_risk,
                )
                for c in args.card
            ]
        else:
            plan = read_vbios_conf(
                Path(args.vbios_conf),
                devs,
                allow_high_power=args.allow_high_power and args.i_understand_risk,
                allow_extreme=args.i_understand_risk,
            )
            entries = list(plan.values())
            for e in entries:
                if args.pl is not None:
                    e.pl_w = args.pl
                if args.clock != VBIOS_STOCK_CEIL_MHZ:
                    e.clock_mhz = args.clock
                if args.vfe is not None:
                    e.vfe_preset = args.vfe
                if args.allow_high_power and args.i_understand_risk:
                    e.allow_high_power = True
                if args.i_understand_risk:
                    e.allow_extreme = True
        results = apply_vbios_plan(
            entries,
            dry_run=args.dry_run,
            save_cache=args.save_cache,
            refresh_cache=args.refresh_cache,
        )
        for r in results:
            tag = "[DRY-RUN]" if r["dry_run"] else "[OK]"
            vfe_s = f"vfe={r['vfe_preset']}" if r["vfe_preset"] else "stock-VFE"
            print(
                f"{tag} {r['bdf']} ({r['ver']}, {r['source']}): {r['clock_mhz']}MHz/{r['pl_w']}W/{vfe_s} "
                f"({r['changed_bytes']} B changed) -> {r['registry']}"
            )
        if results and not args.dry_run:
            print("[NOTE] Staged Soft-vBIOS activates on next GPU adapter init (reboot or driver reload).")

    if target in ("app-clock", "all"):
        _apply_app_clocks(args.card or None, reset=False, dry_run=args.dry_run)

    if target in ("hbm", "all"):
        if args.card and args.ndiv is not None:
            plan_hbm = {norm_bdf(c): args.ndiv for c in args.card}
        else:
            plan_hbm = parse_hbm_conf(Path(args.hbm_conf))
            if args.card:
                want = {norm_bdf(c) for c in args.card}
                plan_hbm = {k: v for k, v in plan_hbm.items() if k in want}
            if args.ndiv is not None:
                plan_hbm = {k: args.ndiv for k in plan_hbm}
        if not plan_hbm:
            print(f"[INFO] No HBM2 targets configured (pass --card & --ndiv, or populate {args.hbm_conf}).")
        for bdf, ndiv in sorted(plan_hbm.items()):
            r = set_hbm_ndiv(
                bdf,
                ndiv,
                dry_run=args.dry_run,
                allow_experimental=args.i_understand_risk,
                force_live=False,
            )
            tag = "[DRY-RUN]" if r["dry_run"] else "[OK]"
            print(
                f"{tag} {r['bdf']}: NDIV {r['old_ndiv']} -> {r['new_ndiv']} ({r['target_mhz']:.1f} MHz) "
                f"metered={r['metered_mhz']} MHz lock={r['lock_ms']} ms"
            )

    if target == "nafll":
        dom_map: Dict[str, int] = {}
        for item in args.domain or []:
            k, v = item.split("=", 1)
            dom_map[k] = int(v)
        if args.card and dom_map:
            plan_nafll = {norm_bdf(c): dom_map for c in args.card}
        else:
            plan_nafll = parse_nafll_conf(Path(args.nafll_conf))
        for bdf, targets in sorted(plan_nafll.items()):
            ch = set_nafll_dividers(bdf, targets, dry_run=args.dry_run, allow_experimental=args.i_understand_risk)
            summary = ", ".join(f"{d}:{v['old_M']}->{v['new_M']}" for d, v in ch.items())
            print(f"[{'DRY-RUN' if args.dry_run else 'OK'}] {bdf}: NAFLL {summary}")

    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    target = args.target
    cards = [norm_bdf(c) for c in args.card] if args.card else list(discover_v100_pci().keys())
    if target in ("hbm", "all"):
        for bdf in cards:
            r = set_hbm_ndiv(bdf, HBM_STOCK_NDIV, dry_run=args.dry_run, wait_idle_sec=0.0, force_live=True)
            print(
                f"[{'DRY-RUN' if r['dry_run'] else 'OK'}] {bdf}: HBM restored NDIV {r['old_ndiv']} -> 65 "
                f"(877.5 MHz, metered={r['metered_mhz']} MHz)"
            )
    if target in ("nafll", "all"):
        for bdf in cards:
            ch = restore_nafll(bdf, dry_run=args.dry_run)
            summary = ", ".join(f"{d}:{v['old_M']}->27" for d, v in ch.items())
            print(f"[{'DRY-RUN' if args.dry_run else 'OK'}] {bdf}: NAFLL restored ({summary})")
    if target in ("app-clock", "all"):
        _apply_app_clocks(cards, reset=True, dry_run=args.dry_run)
    return 0


def cmd_guard(args: argparse.Namespace) -> int:
    if args.status:
        if not GUARD_STATE_FILE.is_file():
            print("volta-doctor guard: no state file yet (service not running?)")
            return 1
        print(GUARD_STATE_FILE.read_text(encoding="utf-8"))
        return 0
    cfg = GuardConfig(
        poll_sec=args.poll_sec,
        soft_temp_c=args.soft_temp,
        soft_watts=args.soft_watts,
        hard_temp_c=args.hard_temp,
        emerg_temp_c=args.emerg_temp,
        hard_watts=args.hard_watts,
        sbe_delta_trip=args.sbe_trip,
        sbe_action=args.sbe_action,
        sbe_stepdown_ndiv=args.sbe_stepdown,
        dry_run=args.dry_run,
    )
    return run_guard_daemon(cfg, once=args.once)


def cmd_install(args: argparse.Namespace) -> int:
    if args.no_guard and (not args.no_vbios or not args.no_hbm) and not args.i_understand_risk:
        print(
            "ERROR: Installing Soft-vBIOS/HBM2 unlock services with --no-guard disables thermal & ECC protection. "
            "Pass --i-understand-risk to confirm.",
            file=sys.stderr,
        )
        return 2
    acts = install_services(
        enable_vbios=not args.no_vbios,
        enable_hbm=not args.no_hbm,
        enable_guard=not args.no_guard,
        sbe_trip=args.sbe_trip,
        sbe_action=args.sbe_action,
        soft_temp_c=args.soft_temp,
        hard_temp_c=args.hard_temp,
        dry_run=args.dry_run,
    )
    for a in acts:
        print(f"  {a}")
    return 0


def cmd_uninstall(args: argparse.Namespace) -> int:
    acts = uninstall_services(purge_config=args.purge_config, dry_run=args.dry_run)
    for a in acts:
        print(f"  {a}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="volta-doctor",
        description="Tesla V100 (GV100) comprehensive diagnostics, Zero-SBE HBM2 yield prober, zero-flash unlock suite, and thermal/ECC guard.",
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # check
    p_chk = sub.add_parser("check", help="Run read-only 10-point hardware & unlock-readiness diagnostics")
    p_chk.add_argument("--card", action="append", default=[], help="Filter to specific PCI BDF(s)")
    p_chk.add_argument("--json", action="store_true", help="Output JSON report")
    p_chk.add_argument("--markdown", action="store_true", help="Output Markdown report")
    p_chk.add_argument("--out", help="Write report to file path")
    p_chk.add_argument("--redact", action="store_true", help="Redact serials, UUIDs, and hostname")
    p_chk.add_argument("--no-bar0", action="store_true", help="Skip BAR0 MMIO reads (non-root mode)")
    p_chk.set_defaults(func=cmd_check)

    # status
    p_st = sub.add_parser("status", help="Show live GPU clocks, ECC, Soft-vBIOS, and guard state")
    p_st.add_argument("--card", action="append", default=[])
    p_st.add_argument("--redact", action="store_true")
    p_st.add_argument("--no-bar0", action="store_true")
    p_st.set_defaults(func=cmd_status)

    # probe
    p_pr = sub.add_parser("probe", help="Run Zero-SBE HBM2 silicon-yield cliff probe, soak, or 4-kernel compute gate")
    p_pr.add_argument("probe_mode", choices=("gate", "soak", "cliff"))
    p_pr.add_argument("--card", action="append", default=[], help="Target PCI BDF(s)")
    p_pr.add_argument("--duration", type=float, default=60.0, help="Duration in seconds (per rung for cliff)")
    p_pr.add_argument("--gib", type=float, default=None, help="VRAM GiB footprint (default ~80% of VRAM)")
    p_pr.add_argument("--max-temp", type=int, default=68, help="Abort thermal ceiling in C (default 68)")
    p_pr.add_argument("--start-ndiv", type=int, default=74, help="Starting NDIV for cliff probe (default 74 = 999 MHz)")
    p_pr.add_argument("--max-ndiv", type=int, default=82, help="Max NDIV for cliff probe (default 82 = 1107 MHz)")
    p_pr.add_argument("--step-ndiv", type=int, default=2, help="NDIV step size (default 2 = 27 MHz)")
    p_pr.add_argument("--guard-band", type=int, default=3, help="NDIV steps subtracted from cliff for 24/7 target (default 3)")
    p_pr.add_argument("--no-bank-hammer", action="store_true", help="Disable random bank-conflict hammer")
    p_pr.add_argument("--no-pulsed-droop", action="store_true", help="Disable pulsed HMMA di/dt voltage droop")
    p_pr.add_argument("--allow-sbe", action="store_true", help="Do not fail soak on volatile SBE (not recommended)")
    p_pr.add_argument("--restore-stock", action="store_true", help="Restore stock 877.5 MHz after cliff probe instead of applying recommended NDIV")
    p_pr.add_argument("--write-conf", action="store_true", help="Write recommended NDIV into /etc/volta-doctor/hbm.conf")
    p_pr.add_argument("--conf", default=str(HBM_CONF_PATH))
    p_pr.add_argument("--i-understand-risk", action="store_true", help=f"Allow experimental NDIV > {HBM_SAFE_MAX_NDIV} (up to {HBM_EXP_MAX_NDIV})")
    p_pr.add_argument("--json", action="store_true")
    p_pr.set_defaults(func=cmd_probe)

    # apply
    p_ap = sub.add_parser("apply", help="Apply zero-flash unlocks (vbios, hbm, app-clock, nafll, or all)")
    p_ap.add_argument("target", choices=("vbios", "hbm", "app-clock", "nafll", "all"))
    p_ap.add_argument("--card", action="append", default=[])
    p_ap.add_argument("--pl", type=int, default=None, help=f"Target power limit W (safe: {MAX_SAFE_PL_SXM2_W}W SXM2 / {MAX_SAFE_PL_PCIE_W}W PCIe hard cap)")
    p_ap.add_argument("--clock", type=int, default=VBIOS_STOCK_CEIL_MHZ, help="Target SM boost ceiling MHz (1912 safe; up to 2500 with --i-understand-risk)")
    p_ap.add_argument(
        "--vfe",
        choices=sorted(VFE_PRESETS_4F),
        default=None,
        help="Opt-in VFE curve lift (mild=1.100V, high=1.125V on 4F only; keeps factory thermal derating; requires --i-understand-risk)",
    )
    p_ap.add_argument(
        "--allow-high-power",
        action="store_true",
        help=f"Allow >{MAX_SAFE_PL_SXM2_W}W SXM2 (up to {MAX_EXTREME_PL_SXM2_W}W on 4F; PCIe hard-locked at {MAX_SAFE_PL_PCIE_W}W; requires --i-understand-risk)",
    )
    p_ap.add_argument(
        "--ndiv",
        type=int,
        default=None,
        help=f"Target HBM2 NDIV (65..{HBM_SAFE_MAX_NDIV} safe; up to {HBM_EXP_MAX_NDIV} with --i-understand-risk; GPU must be idle)",
    )
    p_ap.add_argument("--domain", action="append", default=[], help="NAFLL domain=M override (e.g. xbar0=24; experimental)")
    p_ap.add_argument("--vbios-conf", default=str(VBIOS_CONF_PATH))
    p_ap.add_argument("--hbm-conf", default=str(HBM_CONF_PATH))
    p_ap.add_argument("--nafll-conf", default=str(NAFLL_CONF_PATH))
    p_ap.add_argument("--save-cache", action="store_true", help="Cache SHA-256 verified Soft-vBIOS blobs")
    p_ap.add_argument("--refresh-cache", action="store_true", help="Re-read BAR0 PROM and ignore cache")
    p_ap.add_argument("--i-understand-risk", action="store_true", help="Acknowledge experimental/extreme tier unlock risks")
    p_ap.add_argument("--dry-run", action="store_true")
    p_ap.set_defaults(func=cmd_apply)

    # restore
    p_rs = sub.add_parser("restore", help="Instantly restore stock HBM2 / NAFLL / app clocks")
    p_rs.add_argument("target", choices=("hbm", "nafll", "app-clock", "all"))
    p_rs.add_argument("--card", action="append", default=[])
    p_rs.add_argument("--dry-run", action="store_true")
    p_rs.set_defaults(func=cmd_restore)

    # guard
    p_gd = sub.add_parser("guard", help="Run real-time Thermal & Zero-SBE ECC watchdog daemon")
    p_gd.add_argument("--status", action="store_true")
    p_gd.add_argument("--once", action="store_true")
    p_gd.add_argument("--dry-run", action="store_true")
    p_gd.add_argument("--poll-sec", type=float, default=2.0)
    p_gd.add_argument("--soft-temp", type=int, default=67)
    p_gd.add_argument("--soft-watts", type=float, default=180.0)
    p_gd.add_argument("--hard-temp", type=int, default=70)
    p_gd.add_argument("--emerg-temp", type=int, default=75)
    p_gd.add_argument("--hard-watts", type=float, default=160.0)
    p_gd.add_argument("--sbe-trip", type=int, default=1, help="Volatile SBE delta threshold (default 1 = Zero-SBE)")
    p_gd.add_argument("--sbe-action", choices=("restore", "stepdown"), default="restore")
    p_gd.add_argument("--sbe-stepdown", type=int, default=2, help="NDIV step-down on first SBE when --sbe-action=stepdown")
    p_gd.set_defaults(func=cmd_guard)

    # install / uninstall
    p_in = sub.add_parser("install", help="Install & enable systemd persistence services")
    p_in.add_argument("--no-vbios", action="store_true")
    p_in.add_argument("--no-hbm", action="store_true")
    p_in.add_argument("--no-guard", action="store_true")
    p_in.add_argument("--sbe-trip", type=int, default=1)
    p_in.add_argument("--sbe-action", choices=("restore", "stepdown"), default="restore")
    p_in.add_argument("--soft-temp", type=int, default=67)
    p_in.add_argument("--hard-temp", type=int, default=70)
    p_in.add_argument("--i-understand-risk", action="store_true", help="Required if combining --no-guard with unlock services")
    p_in.add_argument("--dry-run", action="store_true")
    p_in.set_defaults(func=cmd_install)

    p_un = sub.add_parser("uninstall", help="Disable & remove systemd services")
    p_un.add_argument("--purge-config", action="store_true")
    p_un.add_argument("--dry-run", action="store_true")
    p_un.set_defaults(func=cmd_uninstall)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"volta-doctor: ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
