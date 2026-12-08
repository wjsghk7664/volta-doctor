"""Verified hardware register map, VBIOS patch specifications, and strict safety bounds for NVIDIA GV100 (Tesla V100).

All offsets and byte assertions in this module are strictly verified against GV100 hardware
and native Tesla V100 ROM families. No proprietary firmware binaries are distributed.

HARD SAFETY BOUNDS:
  - BAR0 writes are strictly whitelisted to 5 clock-divider registers (zero SPI/VRM/PWM/fuse writes).
  - Single-8-pin PCIe V100 (10de:1db6) is hard-capped at 250 W (factory connector/VRM rating).
  - SXM2 V100 (10de:1db1, 4F) defaults to 300 W stock, 350 W safe liquid/high-airflow ceiling,
    and 380 W absolute opt-in maximum (prevents SXM2-to-PCIe adapter PCB / VRM overload).
  - Opt-in VFE presets NEVER exceed NVIDIA's own factory 1.125 V eq2 rail cap and NEVER weaken
    NVIDIA's factory -1093.75 uV/C thermal voltage derating slope.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# GV100 PCI / BAR0 Identity & Guard Constants
# ---------------------------------------------------------------------------

BAR0_LEN = 1 << 24  # 16 MiB
BOOT0_OFF = 0x000000
BOOT0_GV100 = 0x140000A1

# NEVER read inside [FORBIDDEN_READ_START, FORBIDDEN_READ_END); poisons GV100 PRI ring.
FORBIDDEN_READ_START = 0x988000
FORBIDDEN_READ_END = 0x98C000
HBMPLL_COEFF_MC = 0x98BC98  # Write-only broadcast HBM2 PLL coefficient register

# Explicit BAR0 write whitelist — makes writes to SPI flash, VRM PWM, I2C, or fuse controllers impossible.
ALLOWED_BAR0_WRITE_OFFSETS = frozenset(
    {
        HBMPLL_COEFF_MC,  # HBM2 PLL NDIV broadcast
        0x132A04,         # NAFLL GPC/SM M-divider
        0x136404,         # NAFLL XBAR0 M-divider
        0x136E04,         # NAFLL SYS/XBAR-E M-divider
        0x136604,         # NAFLL NVD/video M-divider
    }
)

# Per-FBPA HBM2 PLL status & coefficients (16 FBPAs)
FBPA_CFG_BASE = 0x903C90
FBPA_COEFF_BASE = 0x903C98
FBPA_STRIDE = 0x4000
FBPA_COUNT = 16
CFG_PLL_LOCK = 1 << 5

# 8-PLL 36-bit hardware DRAM clock cycle counters
DRAM_CTR_BASE = 0x130000
DRAM_CTR_STRIDE = 0x100
HBM_PLL_COUNT = 8

# BAR0 PROM read-only mirror
PROM_BASE = 0x300000
PROM_READ_LEN = 327680  # 320 KiB

# Supported GV100 Tesla V100 PCI IDs (V100S 10de:1df6 excluded since already at 1107 MHz stock)
V100_PCI_IDS = {
    "10de:1db1": "Tesla V100-SXM2-16GB",
    "10de:1db4": "Tesla V100-PCIE-16GB",
    "10de:1db5": "Tesla V100-SXM2-32GB",
    "10de:1db6": "Tesla V100-PCIE-32GB",
}
SOFT_VBIOS_SUPPORTED_PCI_IDS = ("10de:1db1", "10de:1db6")

# Stock factory TDP by SKU substring (used by guard to detect power-unlocked cards even at stock HBM)
SKU_STOCK_PL_W = {
    "SXM2": 300.0,
    "PCIE": 250.0,
}

# HBM2 NDIV bounds (f_hbm = 13.5 * NDIV MHz)
HBM_STEP_MHZ = 13.5
HBM_STOCK_NDIV = 65          # 877.5 MHz
HBM_SAFE_MAX_NDIV = 82       # 1107.0 MHz (Tesla V100S factory spec)
HBM_EXP_MAX_NDIV = 84        # 1134.0 MHz (experimental cliff probing ceiling only)
HBM_UNLOCK_THRESHOLD_MHZ = 900.0

# AVFS NAFLL post-divider M domains (stock word: tag=0xB9, P=1, M=27; f_eff = f_pmu * 27 / M)
NAFLL_STOCK_M = 27
NAFLL_MIN_M = 23             # Non-SM domains (xbar0/xbarE/video)
NAFLL_SM_MIN_M = 25          # Stricter floor for SM domain (M<=24 causes immediate low-rail hangs)
NAFLL_MAX_M = 27
NAFLL_EXPECTED_UPPER16 = 0xB901  # Expected tag=0xB9, P=1 before touching low byte
NAFLL_DOMAINS = {
    "sm": (0x132A04, 0x132A50),
    "xbar0": (0x136404, 0x136450),
    "xbarE": (0x136E04, 0x136E50),
    "video": (0x136604, 0x136650),
}
NAFLL_ALIASES = {"gpc": "sm", "sys": "xbarE", "nvd": "video"}

# Core read-only BAR0 telemetry & security registers
REGS_CORE = {
    "PMC_BOOT_0": 0x000000,
    "PMC_ENABLE": 0x000200,
    "PMU_CPUCTL": 0x10A100,
    "VID0_PWM_0": 0x020340,
    "VID0_PWM_1": 0x020344,
    "THERM_TEMP_C": 0x020400,
    "NAFLL_GPC_COEFF": 0x132A04,
    "NAFLL_GPC_DEBUG2": 0x132A50,
    "NAFLL_XBAR0_COEFF": 0x136404,
    "NAFLL_XBAR0_DEBUG2": 0x136450,
    "NAFLL_NVD_COEFF": 0x136604,
    "NAFLL_NVD_DEBUG2": 0x136650,
    "NAFLL_SYS_COEFF": 0x136E04,
    "NAFLL_SYS_DEBUG2": 0x136E50,
    "FBPA_FBIO_PLM": 0x9A08FC,
    "FECS_PLM": 0x409650,
    "FECS_READOUT": 0x409660,
    "FECS_OVERRIDE": 0x409664,
    "TRAP20_PLM": 0x122750,
}

# Hardware fuses (strictly read-only inspection)
REGS_FUSE = {
    "EN_SW_OVERRIDE": 0x021040,
    "FUSECTRL_PRIV_MASK": 0x0210F8,
    "FUSE_OVR_DIS": 0x0213F0,
    "PRIV_SEC_EN": 0x021434,
    "SEC_FUSE_WDATA_SEC": 0x02148C,
    "SEC_FUSE_CTRL_SEC": 0x0215B4,
    "DEVID_OVR_DIS": 0x021584,
    "OPT_PCIE_DEVIDA": 0x0214D8,
    "OPT_ECC_EN": 0x021228,
    "OPT_NVLINK_DISABLE": 0x021684,
    "OPT_DISPLAY_DISABLE": 0x02137C,
    "OPT_SM_FMLA_SPEED_SELECT": 0x0214E0,
    "OPT_SM_IMLA_SPEED_SELECT": 0x021410,
    "OPT_DP_SPEED_SELECT": 0x021224,
    "STATUS_OPT_GPC": 0x021C1C,
    "STATUS_OPT_FBP": 0x021D38,
}

GPC_DEFECTIVE_OFFS = (0x0215C8, 0x021508, 0x02150C, 0x021514, 0x021564, 0x0215AC)
GPC_DISABLE_OFFS = (0x021760, 0x021764, 0x021768, 0x02176C, 0x021770, 0x021774)
GPC_STATUS_BASE = 0x021C38

# ---------------------------------------------------------------------------
# Native Per-Card Zero-Flash Soft-vBIOS Specifications
# ---------------------------------------------------------------------------

# NVIDIA RM driver bug WAR threshold for early G5030201 VBIOS (e.g., 88.00.13.00.02, CL 22,386,146):
# RM unconditionally replaces P[11] Entry[tgpPolicyIdx] with a hardcoded 100W/300W/300W policy in RAM.
RM_G503_POWER_WAR_CL = 22_687_965

MAX_SAFE_PL_SXM2_W = 350     # Conservative ceiling for liquid/high-airflow SXM2-16GB (4F only)
MAX_EXTREME_PL_SXM2_W = 380  # Hard opt-in maximum for dedicated liquid-cooled SXM2 (protects carrier/VRM)
MAX_SAFE_PL_PCIE_W = 250     # Single 8-pin + PCIe slot hard electrical limit
MAX_EXTREME_PL_PCIE_W = 250  # NEVER exceed 250 W on single-connector PCIe V100

VBIOS_STOCK_CEIL_MHZ = 1912
VBIOS_EXTREME_MAX_MHZ = 2500

# Hardened opt-in VFE presets for 88.00.4F.00.09 (requires --i-understand-risk).
# CRITICAL HARDWARE SAFETY POLICY:
#   - NEVER exceed NVIDIA's own stock 1,125,000 uV (1.125 V) eq2 rail ceiling or 1.175 V rail max.
#   - NEVER weaken NVIDIA's stock -1,093.75 uV/C thermal voltage derating slope (prevents hot-carrier aging).
# Stock 4F VFE values:
#   rail_max = 1,175,000 uV (@0x316E2) -> KEPT UNTOUCHED
#   slot0 eq0 = {lo=1,025,000, hi=1,068,750, c0=1,139,843.75, slope=-1,093.75 uV/C} (@0x3178F..0x3179E)
#   eq2 rail ceiling x3 = 1,125,000 uV (@0x317BF, 0x317C3, 0x317C7) -> KEPT UNTOUCHED
#   eq17 freq->V linear = {c0=0.0, c1=0.010074686} (@0x3192F, 0x31933)
STOCK_4F_THERMAL_DERATING_UV_C = -1093.75
VFE_PRESETS_4F = {
    "mild": {
        "description": "Mild cool-die VFE lift (1.100 V cap, <= stock 1.125 V eq2 ceiling, 100% factory -1093.75 uV/C thermal derating)",
        "eq0_lo_uv": 1_050_000.0,
        "eq0_hi_uv": 1_100_000.0,
        "eq0_c0_uv": 1_155_000.0,
        "eq0_slope_uv_c": STOCK_4F_THERMAL_DERATING_UV_C,
        "eq17_c0": -200.0,
        "eq17_c1": 0.0103,
    },
    "high": {
        "description": "Max-factory-rail VFE lift (1.125 V cap matching stock eq2 ceiling, 100% factory -1093.75 uV/C thermal derating; liquid cooling recommended)",
        "eq0_lo_uv": 1_068_750.0,
        "eq0_hi_uv": 1_125_000.0,
        "eq0_c0_uv": 1_170_000.0,
        "eq0_slope_uv_c": STOCK_4F_THERMAL_DERATING_UV_C,
        "eq17_c0": -400.0,
        "eq17_c1": 0.01055,
    },
}

VBIOS_SPECS = {
    "88.00.4F.00.09": {
        "pci_id": "10de:1db1",
        "sku": "V100-SXM2-16GB",
        "bit_b_ver_hex": "004f008809",
        "clock_base": 0x30B00,
        "tlv_offs": (0x0748D, 0x074F9, 0x07514, 0x0752F),
        "slot14_off": 0x318E7,
        "power_off": 0x32A8F,
        "stock_pl_w": 300,
        "safe_max_pl_w": MAX_SAFE_PL_SXM2_W,
        "extreme_max_pl_w": MAX_EXTREME_PL_SXM2_W,
        "rm_pl_clamped": False,
        "vn_tails": (0x0E3FF, 0x3DDFF),
        "vfe_offsets": {
            "eq0": 0x3178F,
            "eq17": 0x3192F,
        },
        "vfe_asserts": [
            ("vfe_rail_max", 0x316E2, "c06e8f49"),
            ("vfe_eq0_lo_hi", 0x3178F, "803e7a4970768249"),
            ("vfe_eq0_c0", 0x31797, "1e248b49"),
            ("vfe_eq0_slope", 0x3179B, "00b888c4"),
            ("vfe_eq2_all3", 0x317BF, "405489494054894940548949"),
            ("vfe_eq17", 0x3192F, "000000004c10253c"),
        ],
        "asserts": [
            ("rom_sig", 0x00000, "55aa"),
            ("tlv1",   0x0748D, "7807"),
            ("tlv2",   0x074F9, "7807"),
            ("tlv3",   0x07514, "7807"),
            ("tlv4",   0x0752F, "7807"),
            ("e0q",    0x30B23, "7e01"),
            ("gpchdr", 0x30B6E, "20054801"),
            ("xbar",   0x30B97, "fa857e01"),
            ("gpcr1",  0x30BC0, "20054801"),
            ("sys",    0x30BE9, "fa857e01"),
            ("slot14", 0x318E7, "0000ef44"),
            ("power",  0x32A8F, "e0930400e0930400"),
        ],
    },
    "88.00.13.00.02": {
        "pci_id": "10de:1db1",
        "sku": "V100-SXM2-16GB",
        "bit_b_ver_hex": "0013008802",
        "clock_base": 0x30500,
        "tlv_offs": (0x0745D, 0x074C9, 0x074E4, 0x074FF),
        "slot14_off": 0x312CE,
        "power_off": 0x3240A,
        "stock_pl_w": 300,
        "safe_max_pl_w": 300,
        "extreme_max_pl_w": 300,
        "rm_pl_clamped": True,
        "rm_pl_note": (
            "NVIDIA RM driver replaces P[11] Entry[2] with hardcoded 100W/300W/300W when "
            "G5030201 build CL (22,386,146) < 22,687,965; spoofing CL disables VoltRail/Thermal WARs "
            "and cross-loading 4F breaks InfoROM/ECC (+4 KiB partition shift)."
        ),
        "vn_tails": (0x0E5FF, 0x3D7FF, 0x3E3FF),
        "vfe_offsets": None,
        "vfe_asserts": [],
        "asserts": [
            ("rom_sig", 0x00000, "55aa"),
            ("tlv1",   0x0745D, "7807"),
            ("tlv2",   0x074C9, "7807"),
            ("tlv3",   0x074E4, "7807"),
            ("tlv4",   0x074FF, "7807"),
            ("e0q",    0x30523, "7e01"),
            ("gpchdr", 0x3056E, "20054801"),
            ("xbar",   0x30597, "fa857e01"),
            ("gpcr1",  0x305C0, "20054801"),
            ("sys",    0x305E9, "fa857e01"),
            ("slot14", 0x312CE, "0000ef44"),
            ("power",  0x3240A, "e0930400e0930400"),
        ],
    },
    "88.00.7E.00.03": {
        "pci_id": "10de:1db6",
        "sku": "V100-PCIE-32GB",
        "bit_b_ver_hex": "007e008803",
        "clock_base": 0x32300,
        "tlv_offs": (0x074AD, 0x07519, 0x07534, 0x0754F),
        "slot14_off": 0x3314F,
        "power_off": 0x3428B,
        "stock_pl_w": 250,
        "safe_max_pl_w": MAX_SAFE_PL_PCIE_W,
        "extreme_max_pl_w": MAX_EXTREME_PL_PCIE_W,
        "rm_pl_clamped": False,
        "vn_tails": (0x0E3FF, 0x3FFFF, 0x411FF),
        "vfe_offsets": None,
        "vfe_asserts": [],
        "asserts": [
            ("rom_sig", 0x00000, "55aa"),
            ("tlv1",   0x074AD, "7807"),
            ("tlv2",   0x07519, "7807"),
            ("tlv3",   0x07534, "7807"),
            ("tlv4",   0x0754F, "7807"),
            ("e0q",    0x32323, "5901"),
            ("gpchdr", 0x3236E, "ce843301"),
            ("xbar",   0x32397, "64055901"),
            ("gpcr1",  0x323C0, "ce843301"),
            ("sys",    0x323E9, "64055901"),
            ("slot14", 0x3314F, "0000ef44"),
            ("power",  0x3428B, "90d0030090d00300"),
        ],
    },
}

# ---------------------------------------------------------------------------
# Standard System Paths
# ---------------------------------------------------------------------------

ETC_DIR = Path("/etc/volta-doctor")
VBIOS_CONF_PATH = ETC_DIR / "vbios.conf"
HBM_CONF_PATH = ETC_DIR / "hbm.conf"
NAFLL_CONF_PATH = ETC_DIR / "nafll.json"
VBIOS_CACHE_DIR = ETC_DIR / "vbios-cache"
VBIOS_MANIFEST_PATH = VBIOS_CACHE_DIR / "manifest.json"
GUARD_STATE_DIR = Path("/run/volta-doctor")
GUARD_STATE_FILE = GUARD_STATE_DIR / "guard-state.json"
SYSTEMD_DIR = Path("/etc/systemd/system")
