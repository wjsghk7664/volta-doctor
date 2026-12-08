"""Experimental AVFS NAFLL Post-Divider (M) Reader & Tuner for Tesla V100 (GV100).

Hardware mechanism:
  Each AVFS NAFLL domain exposes a post-divider M in the low byte of +0x04
  (stock word: tag=0xB9, P=1, M=27). Effective clock scales by `27 / M` at the
  existing rail voltage without flashing VBIOS.

IMPORTANT STABILITY WARNING:
  Lowering `sm` M below 27 can wedge GV100 during P0 -> P8 idle transitions on some cards
  (particularly low-rail PCIe models) when compute clients exit. For 24/7 production use,
  prefer native Soft-vBIOS (`volta-doctor apply vbios`) which uses 100% factory PMU DVFS.
  Use NAFLL tuning only when explicitly opted in (`--i-understand-risk`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

from .constants import NAFLL_ALIASES, NAFLL_DOMAINS, NAFLL_MAX_M, NAFLL_MIN_M, NAFLL_STOCK_M
from .utils import norm_bdf, open_bar0, require_root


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
    """Write NAFLL post-divider M values on a single GV100 (or restore to stock M=27)."""
    norm_targets = {canonical_domain(k): int(v) for k, v in targets.items()}
    restoring_only = all(v == NAFLL_STOCK_M for v in norm_targets.values())
    if not restoring_only and not allow_experimental:
        raise ValueError(
            "NAFLL M-divider tuning below stock M=27 is experimental (can hang on P0->P8 idle transitions). "
            "Pass --i-understand-risk to enable, or use `volta-doctor apply vbios` for 24/7 boost."
        )
    for dom, m_val in norm_targets.items():
        if not (NAFLL_MIN_M <= m_val <= NAFLL_MAX_M):
            raise ValueError(f"NAFLL {dom} M={m_val} outside safe bounds [{NAFLL_MIN_M}, {NAFLL_MAX_M}]")
    if not dry_run:
        require_root("Programming NAFLL M-dividers via BAR0")

    nbdf = norm_bdf(bdf)
    changes: Dict[str, dict] = {}
    with open_bar0(nbdf, writable=not dry_run) as bar0:
        for dom, want_m in norm_targets.items():
            coeff_off, _ = NAFLL_DOMAINS[dom]
            cur = bar0.rd(coeff_off, f"NAFLL_{dom}_COEFF")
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
