"""systemd service generator, installer, and clean uninstaller for volta-doctor."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Dict, List

from .constants import (
    ETC_DIR,
    HBM_CONF_PATH,
    SYSTEMD_DIR,
    VBIOS_CONF_PATH,
)
from .guard import GuardConfig
from .utils import require_root


def resolve_executable() -> str:
    found = shutil.which("volta-doctor")
    if found:
        return found
    return "/usr/local/bin/volta-doctor"


def render_units(
    exe: str,
    *,
    sbe_trip: int = 1,
    sbe_action: str = "restore",
    soft_temp_c: int = 67,
    hard_temp_c: int = 70,
) -> Dict[str, str]:
    """Render systemd unit definitions for Soft-vBIOS, HBM2 clocks, and Thermal/ECC guard."""
    return {
        "volta-doctor-vbios.service": f"""[Unit]
Description=volta-doctor: Stage native zero-flash Soft-vBIOS on Tesla V100 GPUs
DefaultDependencies=no
After=systemd-modules-load.service local-fs.target
Before=nvidia-persistenced.service display-manager.service multi-user.target

[Service]
Type=oneshot
ExecStart={exe} apply vbios --save-cache
RemainAfterExit=yes
TimeoutStartSec=30

[Install]
WantedBy=multi-user.target
""",
        "volta-doctor-hbm.service": f"""[Unit]
Description=volta-doctor: Apply verified per-card HBM2 clocks and max app clocks on Tesla V100 GPUs
Wants=nvidia-persistenced.service
After=nvidia-persistenced.service volta-doctor-vbios.service
Before=volta-doctor-guard.service multi-user.target

[Service]
Type=oneshot
ExecStartPre=/bin/sleep 3
ExecStart={exe} apply app-clock
ExecStart={exe} apply hbm
ExecStop={exe} restore hbm
RemainAfterExit=yes
TimeoutStartSec=90

[Install]
WantedBy=multi-user.target
""",
        "volta-doctor-guard.service": f"""[Unit]
Description=volta-doctor: Real-time Thermal & Zero-SBE ECC Watchdog for Tesla V100 GPUs
Wants=nvidia-persistenced.service
After=nvidia-persistenced.service volta-doctor-hbm.service

[Service]
Type=simple
ExecStart={exe} guard --sbe-trip {sbe_trip} --sbe-action {sbe_action} --soft-temp {soft_temp_c} --hard-temp {hard_temp_c}
Restart=always
RestartSec=5
Nice=-5

[Install]
WantedBy=multi-user.target
""",
    }


def install_services(
    *,
    enable_vbios: bool = True,
    enable_hbm: bool = True,
    enable_guard: bool = True,
    sbe_trip: int = 1,
    sbe_action: str = "restore",
    soft_temp_c: int = 67,
    hard_temp_c: int = 70,
    dry_run: bool = False,
) -> List[str]:
    """Install systemd services and scaffold default `/etc/volta-doctor/` config files if absent."""
    # Validate guard thermal/ECC bounds before writing systemd units
    GuardConfig(
        soft_temp_c=soft_temp_c,
        hard_temp_c=hard_temp_c,
        emerg_temp_c=max(75, hard_temp_c + 5),
        sbe_delta_trip=sbe_trip,
        sbe_action=sbe_action,
    )
    if not dry_run:
        require_root("Installing volta-doctor systemd services")
    exe = resolve_executable()
    units = render_units(
        exe,
        sbe_trip=sbe_trip,
        sbe_action=sbe_action,
        soft_temp_c=soft_temp_c,
        hard_temp_c=hard_temp_c,
    )
    selected: List[str] = []
    if enable_vbios:
        selected.append("volta-doctor-vbios.service")
    if enable_hbm:
        selected.append("volta-doctor-hbm.service")
    if enable_guard:
        selected.append("volta-doctor-guard.service")

    actions: List[str] = []
    if not dry_run:
        ETC_DIR.mkdir(parents=True, exist_ok=True)
        if not VBIOS_CONF_PATH.is_file():
            VBIOS_CONF_PATH.write_text(
                "# volta-doctor native Soft-vBIOS configuration (default: 1912 MHz / stock-PL / stock-VFE)\n"
                "# Format: <BDF | ALL_V100 | ALL_SXM2> [PL_W] [clock=<MHz>] [vfe=<mild|high>]\n"
                "# Note: >350W SXM2 (max 380W), clock >1912 MHz, or vfe=<mild|high> require explicit\n"
                "#       `I_UNDERSTAND_RISK=YES` (and `ALLOW_HIGH_POWER=YES` for >350W) in this file.\n"
                "ALL_V100\n",
                encoding="utf-8",
            )
            actions.append(f"created {VBIOS_CONF_PATH}")
        if not HBM_CONF_PATH.is_file():
            HBM_CONF_PATH.write_text(
                "# volta-doctor per-card HBM2 NDIV overrides (f_hbm = 13.5 * NDIV MHz; stock = 65 -> 877.5 MHz)\n"
                "# Run `sudo volta-doctor probe cliff --card <BDF> --write-conf` to populate verified values.\n",
                encoding="utf-8",
            )
            actions.append(f"created {HBM_CONF_PATH}")

        for name in selected:
            dest = SYSTEMD_DIR / name
            dest.write_text(units[name], encoding="utf-8")
            actions.append(f"wrote {dest}")

        subprocess.run(["systemctl", "daemon-reload"], check=True)
        for name in selected:
            subprocess.run(["systemctl", "enable", name], check=True)
            actions.append(f"enabled {name}")
    else:
        for name in selected:
            actions.append(f"[dry-run] would install & enable {SYSTEMD_DIR / name}")
    return actions


def uninstall_services(*, purge_config: bool = False, dry_run: bool = False) -> List[str]:
    """Disable and remove volta-doctor systemd units (optionally purging `/etc/volta-doctor`)."""
    if not dry_run:
        require_root("Uninstalling volta-doctor systemd services")
    unit_names = [
        "volta-doctor-guard.service",
        "volta-doctor-hbm.service",
        "volta-doctor-vbios.service",
    ]
    actions: List[str] = []
    for name in unit_names:
        dest = SYSTEMD_DIR / name
        if dry_run:
            actions.append(f"[dry-run] would disable & remove {dest}")
            continue
        subprocess.run(["systemctl", "disable", "--now", name], capture_output=True, check=False)
        if dest.is_file():
            dest.unlink()
            actions.append(f"removed {dest}")
    if not dry_run:
        subprocess.run(["systemctl", "daemon-reload"], check=False)
        if purge_config and ETC_DIR.is_dir():
            shutil.rmtree(ETC_DIR)
            actions.append(f"purged {ETC_DIR}")
    elif purge_config:
        actions.append(f"[dry-run] would purge {ETC_DIR}")
    return actions
