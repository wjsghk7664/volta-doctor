"""Experimental AVFS NAFLL Post-Divider (M) Reader & Tuner for Tesla V100 (GV100).

Hardware mechanism:
  Each AVFS NAFLL domain exposes a post-divider M in the low byte of +0x04
  (stock word: 0xB901001B -> tag=0xB9, P=1, M=27). Effective clock scales by
  `27 / M` at the existing rail voltage without flashing VBIOS.

Safety Guards:
  - Strict Tesla V100 PCI ID allowlist (`V100_PCI_IDS`).
  - Verifies upper 16 bits == `0xB901` (`tag=0xB9, P=1`) before modifying low byte.
  - Stricter floor on `sm` (`M >= 25`) vs non-SM domains (`M >= 23`).
  - Requires GPU idle (0 compute apps) before lowering `M < 27`; restoring `M = 27` is always allowed.
  - Gated behind `--i-understand-risk`: lowering `sm` M below 27 can wedge GV100 during
    P0 -> P8 idle transitions. For 24/7 operation, prefer native Soft-vBIOS.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from .constants import (
    NAFLL_ALIASES,
    NAFLL_DOMAINS,
    NAFLL_EXPECTED_UPPER16,
    NAFLL_MAX_M,
    NAFLL_MIN_M,
    NAFLL_SM_MIN_M,
    NAFLL_STOCK_M,
)
from .utils import discover_v100_pci, norm_bdf, open_bar0, query_compute_apps, require_root


def canonical_domain(name: str) -> str:
    low = name.strip()
    if low in NAFLL_DOMAINS:
        return low
    low_lc = low.lower()
    if low_lc in NAFLL_ALIASES:
        return NAFLL_ALIASES[low_lc]
    for k in NAFLL_DOMAINS:
        if k.lower() == low_lc:
            return k
    raise ValueError(f"Unknown NAFLL domain {name!r}; valid: {sorted(NAFLL_DOMAINS)}")


def read_nafll_state(bdf: str) -> Dict[str, dict]:
    """Read current NAFLL M-dividers and live DEBUG2 registers strictly read-only."""
    out: Dict[str, dict] = {}
    with open_bar0(bdf, writable=False) as bar0:
        for dom, (coeff_off, dbg_off) in NAFLL_DOMAINS.items():
            coeff = bar0.rd(coeff_off, f"NAFLL_{dom}_COEFF")
            dbg = bar0.rd(dbg_off, f"NAFLL_{dom}_DEBUG2")
            m_val = coeff & 0xFF
            tag = (coeff >> 24) & 0xFF
            p_div = (coeff >> 16) & 0xFF
            scale = (NAFLL_STOCK_M / m_val) if m_val > 0 else 0.0
            out[dom] = {
                "coeff": f"0x{coeff:08X}",
                "debug2": f"0x{dbg:08X}",
                "tag": f"0x{tag:02X}",
                "P": p_div,
                "M": m_val,
                "scale_vs_stock": round(scale, 4),
            }
    return out


def set_nafll_dividers(
    bdf: str,
    targets: Dict[str, int],
    *,
    dry_run: bool = False,
    allow_experimental: bool = False,
) -> Dict[str, dict]:
    """Write NAFLL post-divider M values on a single Tesla V100 (or restore to stock M=27)."""
    norm_targets = {canonical_domain(k): int(v) for k, v in targets.items()}
    restoring_only = all(v == NAFLL_STOCK_M for v in norm_targets.values())
    if not restoring_only and not allow_experimental:
        raise ValueError(
            "NAFLL M-divider tuning below stock M=27 is experimental (can hang on P0->P8 idle transitions). "
            "Pass --i-understand-risk to enable, or use `volta-doctor apply vbios` for 24/7 boost."
        )
    for dom, m_val in norm_targets.items():
        floor = NAFLL_SM_MIN_M if dom == "sm" else NAFLL_MIN_M
        if not (floor <= m_val <= NAFLL_MAX_M):
            raise ValueError(f"NAFLL {dom} M={m_val} outside safe bounds [{floor}, {NAFLL_MAX_M}]")
    if not dry_run:
        require_root("Programming NAFLL M-dividers via BAR0")

    nbdf = norm_bdf(bdf)
    pci_devs = discover_v100_pci()
    if nbdf not in pci_devs:
        raise RuntimeError(f"{nbdf}: not a supported Tesla V100 PCI device")

    if not dry_run and not restoring_only:
        apps = [a for a in query_compute_apps() if a["bdf"] == nbdf]
        if apps:
            raise RuntimeError(f"{nbdf}: {len(apps)} active compute app(s) attached — refusing live NAFLL overclock")

    changes: Dict[str, dict] = {}
    with open_bar0(nbdf, writable=not dry_run) as bar0:
        for dom, want_m in norm_targets.items():
            coeff_off, _ = NAFLL_DOMAINS[dom]
            cur = bar0.rd(coeff_off, f"NAFLL_{dom}_COEFF")
            upper16 = (cur >> 16) & 0xFFFF
            if upper16 != NAFLL_EXPECTED_UPPER16:
                raise RuntimeError(
                    f"{nbdf}: unexpected NAFLL {dom} register format 0x{cur:08X} "
                    f"(expected upper16=0x{NAFLL_EXPECTED_UPPER16:04X}); refusing write"
                )
            cur_m = cur & 0xFF
            new_word = (cur & ~0xFF) | (want_m & 0xFF)
            if not dry_run and new_word != cur:
                bar0.wr(coeff_off, new_word, f"NAFLL_{dom}_COEFF")
                rb = bar0.rd(coeff_off, f"NAFLL_{dom}_COEFF_RB")
                if rb != new_word:
                    raise RuntimeError(f"{nbdf}: NAFLL {dom} readback 0x{rb:08X} != 0x{new_word:08X}")
            changes[dom] = {
                "old_M": cur_m,
                "new_M": want_m,
                "changed": cur_m != want_m,
                "dry_run": dry_run,
            }
    return changes


def restore_nafll(bdf: str, *, dry_run: bool = False) -> Dict[str, dict]:
    """Restore all NAFLL domains on `bdf` back to factory M=27."""
    return set_nafll_dividers(
        bdf,
        {dom: NAFLL_STOCK_M for dom in NAFLL_DOMAINS},
        dry_run=dry_run,
        allow_experimental=True,
    )


def parse_nafll_conf(conf_path: Path) -> Dict[str, Dict[str, int]]:
    if not conf_path.is_file():
        return {}
    raw = json.loads(conf_path.read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, int]] = {}
    for bdf, doms in raw.items():
        out[norm_bdf(bdf)] = {canonical_domain(k): int(v) for k, v in doms.items()}
    return out
