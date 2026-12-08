"""Comprehensive 10-point hardware diagnostics & unlock-readiness audit for Tesla V100 (GV100).

Strictly READ-ONLY: never writes BAR0, PCI config, clocks, power limits, or flash.
Supports terminal tables, JSON, and Markdown reports, with `--redact` to scrub
serials/UUIDs/hostnames for safe public sharing.
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import re
import socket
import subprocess
from typing import Dict, List, Optional

from .constants import (
    GPC_DEFECTIVE_OFFS,
    GPC_DISABLE_OFFS,
    GPC_STATUS_BASE,
    GUARD_STATE_FILE,
    HBM_UNLOCK_THRESHOLD_MHZ,
    REGS_CORE,
    REGS_FUSE,
    VBIOS_SPECS,
)
from .hbm import meter_hbm_mhz, survey_hbm_pll
from .utils import (
    discover_v100_pci,
    norm_bdf,
    open_bar0,
    query_compute_apps,
    query_nvidia_smi,
)
from .vbios import dump_prom_readonly, parse_vbios_metadata, read_registry_state


def parse_dmesg_aer_and_xids(dmesg_text: str) -> Dict[str, Dict[str, int]]:
    """Parse per-BDF PCIe AER Correctable/Uncorrectable and NVRM Xid counts from dmesg text."""
    per_bdf: Dict[str, Dict[str, int]] = {}

    def _slot(bdf: str) -> Dict[str, int]:
        nb = norm_bdf(bdf)
        return per_bdf.setdefault(nb, {"aer_corr": 0, "aer_uncorr": 0, "xid": 0})

    for ln in dmesg_text.splitlines():
        m_aer = re.search(r"AER:\s+(Correctable|Uncorrectable).*?from\s+([0-9a-fA-F:.]+)", ln)
        if m_aer:
            kind, bdf = m_aer.group(1), m_aer.group(2)
            slot = _slot(bdf)
            if kind == "Correctable":
                slot["aer_corr"] += 1
            else:
                slot["aer_uncorr"] += 1
            continue
        m_xid = re.search(r"NVRM:\s+Xid\s+\(PCI:([0-9a-fA-F:]+)\)", ln)
        if m_xid:
            raw = m_xid.group(1)
            bdf = f"{raw}.0" if "." not in raw else raw
            _slot(bdf)["xid"] += 1
    return per_bdf


def grade_hbm_health(gpu: dict) -> Dict[str, object]:
    """Compute heuristic HBM2 silicon health grade & conservative recommended max NDIV."""
    vol_dbe = int(gpu.get("vol_dbe", 0))
    ret_pending = str(gpu.get("ret_pending", "No"))
    ret_dbe = int(gpu.get("ret_dbe", 0))
    ret_sbe = int(gpu.get("ret_sbe", 0))
    vol_sbe = int(gpu.get("vol_sbe", 0))

    if vol_dbe > 0 or ret_pending == "Yes":
        return {
            "grade": "D",
            "recommended_start_ndiv": 65,
            "note": "Active DBE or pending page retirement — keep stock 877.5 MHz and reset/reboot GPU.",
        }
    if ret_dbe >= 2 or ret_sbe >= 8 or vol_sbe > 0:
        return {
            "grade": "C",
            "recommended_start_ndiv": 74,
            "note": "Elevated ECC/retirement history — probe conservatively from 999 MHz (NDIV 74) with 4-step guard-band.",
        }
    if ret_dbe == 1 or ret_sbe > 0:
        return {
            "grade": "B",
            "recommended_start_ndiv": 76,
            "note": "Minor historical retired pages — probe from 1026 MHz (NDIV 76) with 3-4 step guard-band.",
        }
    return {
        "grade": "A",
        "recommended_start_ndiv": 78,
        "note": "Clean ECC & 0 retired pages — ready for Zero-SBE cliff probe (typical 24/7 sweet spot 1053-1080 MHz).",
    }


def detect_cooling_skew(gpus: List[dict], skew_threshold_c: int = 10) -> List[dict]:
    """Flag GPUs running abnormally hot relative to same-SKU peers on the same host."""
    warnings: List[dict] = []
    by_sku: Dict[str, List[dict]] = {}
    for g in gpus:
        by_sku.setdefault(g.get("name", "unknown"), []).append(g)
    for sku, grp in by_sku.items():
        if len(grp) < 2:
            continue
        min_t = min(g["temp_gpu_c"] for g in grp)
        for g in grp:
            delta = g["temp_gpu_c"] - min_t
            if delta >= skew_threshold_c:
                warnings.append(
                    {
                        "bdf": g["bdf"],
                        "sku": sku,
                        "temp_gpu_c": g["temp_gpu_c"],
                        "peer_min_c": min_t,
                        "delta_c": delta,
                        "message": (
                            f"{g['bdf']} is +{delta}C warmer than coolest {sku} peer ({min_t}C) "
                            "— inspect thermal paste / waterblock seating before raising power or HBM clocks."
                        ),
                    }
                )
    return warnings


def _query_pcie_details(bdf: str) -> dict:
    info: dict = {}
    try:
        out = subprocess.check_output(["lspci", "-vvv", "-s", bdf], text=True, stderr=subprocess.DEVNULL, timeout=5)
        m_mps = re.search(r"MaxPayload\s+(\d+)\s+bytes", out)
        m_mrr = re.search(r"MaxReadReq\s+(\d+)\s+bytes", out)
        m_ext = re.search(r"ExtTag([+-])", out)
        m_ro = re.search(r"RlxdOrd([+-])", out)
        m_bar1 = re.search(r"Region 1: Memory at .*?\[size=([0-9A-Za-z]+)\]", out)
        if m_mps:
            info["max_payload_b"] = int(m_mps.group(1))
        if m_mrr:
            info["max_read_req_b"] = int(m_mrr.group(1))
        if m_ext:
            info["ext_tag"] = m_ext.group(1) == "+"
        if m_ro:
            info["relaxed_ordering"] = m_ro.group(1) == "+"
        if m_bar1:
            info["bar1_size"] = m_bar1.group(1)
    except Exception:
        pass
    return info


def _query_nvlink_summary() -> Dict[int, dict]:
    res: Dict[int, dict] = {}
    try:
        out = subprocess.check_output(["nvidia-smi", "nvlink", "-s"], text=True, stderr=subprocess.DEVNULL, timeout=10)
        cur_idx: Optional[int] = None
        for ln in out.splitlines():
            m_gpu = re.match(r"GPU\s+(\d+):", ln.strip())
            if m_gpu:
                cur_idx = int(m_gpu.group(1))
                res[cur_idx] = {"active_links": 0, "link_gbps": []}
                continue
            if cur_idx is not None:
                m_lnk = re.search(r"Link\s+\d+:\s+([0-9.]+)\s+GB/s", ln)
                if m_lnk:
                    res[cur_idx]["active_links"] += 1
                    res[cur_idx]["link_gbps"].append(float(m_lnk.group(1)))
    except Exception:
        pass
    return res


def _read_bar0_diagnostics(bdf: str, include_prom: bool = True) -> dict:
    with open_bar0(bdf, writable=False) as bar0:
        core = {k: bar0.rd(v, k) for k, v in REGS_CORE.items()}
        fuses = {k: bar0.rd(v, k) for k, v in REGS_FUSE.items()}

        # TPC / SM binning breakdown
        disabled_tpcs = 0
        pure_binned: List[str] = []
        defective: List[str] = []
        for g in range(6):
            st = bar0.rd(GPC_STATUS_BASE + 4 * g, f"GPC{g}_ST") & 0x7F
            df = bar0.rd(GPC_DEFECTIVE_OFFS[g], f"GPC{g}_DEF") & 0x7F
            for t in range(7):
                if (st >> t) & 1:
                    disabled_tpcs += 1
                    if (df >> t) & 1:
                        defective.append(f"GPC{g}.TPC{t}")
                    else:
                        pure_binned.append(f"GPC{g}.TPC{t}")

        period = core["VID0_PWM_0"] & 0xFFF
        duty = core["VID0_PWM_1"] & 0xFFF
        rail_uv = (300_000 + (duty * 1_000_000) // period) if period > 0 else None

        nafll = {
            "sm": core["NAFLL_GPC_COEFF"] & 0xFF,
            "xbar0": core["NAFLL_XBAR0_COEFF"] & 0xFF,
            "xbarE": core["NAFLL_SYS_COEFF"] & 0xFF,
            "video": core["NAFLL_NVD_COEFF"] & 0xFF,
        }

        hbm_pll = survey_hbm_pll(bar0)
        hbm_meter = meter_hbm_mhz(bar0, window_s=0.15)

        vbios_meta: Optional[dict] = None
        if include_prom:
            try:
                raw_prom = dump_prom_readonly(bdf)
                vbios_meta = parse_vbios_metadata(raw_prom)
            except Exception as exc:
                vbios_meta = {"error": str(exc)}

        return {
            "pmc_boot_0": f"0x{core['PMC_BOOT_0']:08X}",
            "bar0_temp_c": core["THERM_TEMP_C"] & 0x1FF,
            "rail_mv": round(rail_uv / 1000.0, 1) if rail_uv is not None else None,
            "nafll_m": nafll,
            "hbm_ndiv": hbm_pll["ndiv"],
            "hbm_locked": hbm_pll["locked_count"],
            "hbm_metered_mhz": round(float(hbm_meter["mean_mhz"]), 1),
            "hbm_unlocked": float(hbm_meter["mean_mhz"]) > HBM_UNLOCK_THRESHOLD_MHZ,
            "active_sm": (42 - disabled_tpcs) * 2,
            "pure_binned_tpcs": pure_binned,
            "defective_tpcs": defective,
            "fuse_ovr_dis": bool(fuses["FUSE_OVR_DIS"] & 1),
            "priv_sec_en": bool(fuses["PRIV_SEC_EN"] & 1),
            "fp64_full_rate": (fuses["OPT_DP_SPEED_SELECT"] & 1) == 0,
            "vbios_prom": vbios_meta,
        }


def run_diagnostics(
    *,
    cards: Optional[List[str]] = None,
    read_bar0: bool = True,
    redact: bool = False,
) -> dict:
    """Execute full read-only diagnostics across Tesla V100 GPUs on this host."""
    want_set = {norm_bdf(c) for c in cards} if cards else None
    pci_devs = discover_v100_pci()
    smi_rows = query_nvidia_smi()
    apps = query_compute_apps()
    nvlink = _query_nvlink_summary()

    try:
        dmesg_txt = subprocess.check_output(["dmesg"], text=True, stderr=subprocess.DEVNULL, timeout=5)
    except Exception:
        dmesg_txt = ""
    aer_xid = parse_dmesg_aer_and_xids(dmesg_txt)

    guard_state: Optional[dict] = None
    if GUARD_STATE_FILE.is_file():
        try:
            guard_state = json.loads(GUARD_STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            guard_state = None

    gpu_reports: List[dict] = []
    for g in smi_rows:
        bdf = g["bdf"]
        if want_set and bdf not in want_set:
            continue
        if "V100" not in g["name"]:
            continue

        bar0_info: Optional[dict] = None
        if read_bar0 and (not hasattr(os, "geteuid") or os.geteuid() == 0):
            try:
                bar0_info = _read_bar0_diagnostics(bdf)
            except Exception as exc:
                bar0_info = {"error": str(exc)}

        ver = g["vbios_version"]
        spec = VBIOS_SPECS.get(ver)
        aer = aer_xid.get(bdf, {"aer_corr": 0, "aer_uncorr": 0, "xid": 0})
        card_apps = [a for a in apps if a["bdf"] == bdf]
        health = grade_hbm_health(g)
        reg_state = read_registry_state(bdf)

        findings: List[dict] = []
        if g["compute_mode"] != "Default":
            findings.append({"severity": "WARN", "code": "COMPUTE_MODE", "msg": f"Compute mode is {g['compute_mode']} (not Default)"})
        if g["vol_dbe"] > 0 or g["ret_pending"] == "Yes":
            findings.append({"severity": "CRIT", "code": "ECC_DBE", "msg": f"Volatile DBE={g['vol_dbe']}, pending_retirement={g['ret_pending']}"})
        elif g["vol_sbe"] > 0:
            findings.append({"severity": "WARN", "code": "ECC_SBE", "msg": f"Volatile SBE={g['vol_sbe']} — step down HBM2 clock by 2-4 NDIV"})
        if aer["xid"] > 0:
            findings.append({"severity": "CRIT", "code": "XID", "msg": f"{aer['xid']} NVRM Xid event(s) in current dmesg"})
        if aer["aer_uncorr"] > 0:
            findings.append({"severity": "CRIT", "code": "PCIE_AER_UNCORR", "msg": f"{aer['aer_uncorr']} uncorrectable PCIe AER error(s)"})
        elif aer["aer_corr"] >= 50:
            findings.append({"severity": "INFO", "code": "PCIE_AER_CORR", "msg": f"{aer['aer_corr']} correctable PCIe AER RxErr(s) (physical link/riser noise, non-fatal)"})
        if spec and spec.get("rm_pl_clamped"):
            findings.append({"severity": "INFO", "code": "RM_300W_WAR", "msg": f"{ver} is clamped to 300 W by NVIDIA RM driver (CL < 22,687,965); 1912 MHz boost still unlocks cleanly"})
        if bar0_info and isinstance(bar0_info.get("nafll_m"), dict):
            if bar0_info["nafll_m"].get("sm", 27) < 27:
                findings.append({"severity": "WARN", "code": "NAFLL_SM_MOD", "msg": f"NAFLL sm M={bar0_info['nafll_m']['sm']} (<27): risk of P0->P8 idle transition hang"})

        entry = {
            **g,
            "pci_id": pci_devs.get(bdf, {}).get("pci_id", "unknown"),
            "pcie": _query_pcie_details(bdf),
            "nvlink": nvlink.get(g["index"], {"active_links": 0, "link_gbps": []}),
            "dmesg": aer,
            "soft_vbios_registry": reg_state,
            "soft_vbios_supported": ver in VBIOS_SPECS,
            "rm_pl_300w_clamped": bool(spec.get("rm_pl_clamped")) if spec else False,
            "hbm_health": health,
            "active_apps": len(card_apps),
            "bar0": bar0_info,
            "guard": (guard_state or {}).get("cards", {}).get(bdf),
            "findings": findings,
        }
        if redact:
            entry["serial"] = "REDACTED"
            entry["uuid"] = f"GPU-REDACTED-{g['index']}"
            if isinstance(entry.get("bar0"), dict) and isinstance(entry["bar0"].get("vbios_prom"), dict):
                entry["bar0"]["vbios_prom"]["card_fingerprint"] = "REDACTED"
        gpu_reports.append(entry)

    skew_warnings = detect_cooling_skew(gpu_reports)
    for sw in skew_warnings:
        for gr in gpu_reports:
            if gr["bdf"] == sw["bdf"]:
                gr["findings"].append({"severity": "WARN", "code": "COOLING_SKEW", "msg": sw["message"]})

    return {
        "schema": "volta-doctor/check/v1",
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "hostname": "REDACTED" if redact else socket.gethostname(),
        "kernel": platform.release(),
        "gpu_count": len(gpu_reports),
        "cooling_skew_warnings": skew_warnings,
        "gpus": gpu_reports,
    }


def format_report_text(report: dict) -> str:
    lines = [
        f"volta-doctor check | host={report['hostname']} | kernel={report['kernel']} | "
        f"GPUs={report['gpu_count']} | {report['timestamp']}",
        "-" * 118,
        f"{'IDX':>3} {'BDF':12} {'SKU':17} {'VBIOS':14} {'PL(W)':>9} {'SM_MAX':>6} "
        f"{'HBM(MHz)':>9} {'TEMP':>6} {'ECC(V)':>7} {'RET(S/D)':>8} {'NVL':>3} {'GRD':>3} {'MODE'}",
        "-" * 118,
    ]
    for g in report["gpus"]:
        b0 = g.get("bar0") or {}
        hbm_val = b0.get("hbm_metered_mhz") if isinstance(b0, dict) and b0.get("hbm_metered_mhz") else g["mem_mhz"]
        sku = g["name"].replace("Tesla ", "")[:17]
        pl_s = f"{g['power_limit_w']:.0f}/{g['power_max_w']:.0f}"
        nvl = g["nvlink"]["active_links"]
        grd = g["hbm_health"]["grade"]
        lines.append(
            f"{g['index']:>3} {g['bdf']:12} {sku:17} {g['vbios_version']:14} {pl_s:>9} "
            f"{g['sm_max_mhz']:>6} {hbm_val:>9.1f} {g['temp_gpu_c']:>5}C "
            f"{g['vol_sbe']:>3}/{g['vol_dbe']:<3} {g['ret_sbe']:>3}/{g['ret_dbe']:<4} "
            f"{nvl:>3} {grd:>3} {g['compute_mode']}"
        )
    lines.append("-" * 118)
    any_findings = False
    for g in report["gpus"]:
        for f in g["findings"]:
            any_findings = True
            lines.append(f"[{f['severity']}] {g['bdf']} ({f['code']}): {f['msg']}")
    if not any_findings:
        lines.append("[OK] All GPUs passed health checks with zero warnings.")
    return "\n".join(lines)


def format_report_markdown(report: dict) -> str:
    lines = [
        f"# volta-doctor Hardware Diagnostic Report",
        "",
        f"- **Timestamp:** `{report['timestamp']}`",
        f"- **Host:** `{report['hostname']}` (`{report['kernel']}`)",
        f"- **Tesla V100 GPUs:** `{report['gpu_count']}`",
        "",
        "| Idx | BDF | SKU | VBIOS | PL (Cur/Max) | Max SM | HBM2 (Metered) | Temp | Volatile ECC | Retired (SBE/DBE) | NVLink | Grade | Mode |",
        "|---:|---|---|---|---:|---:|---:|---:|---|---|---:|:---:|---|",
    ]
    for g in report["gpus"]:
        b0 = g.get("bar0") or {}
        hbm_val = b0.get("hbm_metered_mhz") if isinstance(b0, dict) and b0.get("hbm_metered_mhz") else g["mem_mhz"]
        lines.append(
            f"| {g['index']} | `{g['bdf']}` | {g['name']} | `{g['vbios_version']}` | "
            f"{g['power_limit_w']:.0f} / {g['power_max_w']:.0f} W | {g['sm_max_mhz']} MHz | "
            f"{hbm_val:.1f} MHz | {g['temp_gpu_c']}°C | {g['vol_sbe']} / {g['vol_dbe']} | "
            f"{g['ret_sbe']} / {g['ret_dbe']} | {g['nvlink']['active_links']} | **{g['hbm_health']['grade']}** | {g['compute_mode']} |"
        )
    lines.append("")
    lines.append("## Findings")
    found = False
    for g in report["gpus"]:
        for f in g["findings"]:
            found = True
            lines.append(f"- **[{f['severity']}] `{g['bdf']}` (`{f['code']}`):** {f['msg']}")
    if not found:
        lines.append("- **[OK]** No warnings or errors detected.")
    return "\n".join(lines)
