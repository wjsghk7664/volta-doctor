# volta-doctor

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#quick-start"><img src="https://img.shields.io/badge/Target-NVIDIA%20Tesla%20V100%20%28GV100%29-76B900.svg" alt="Target Tesla V100" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Python-3.9%2B%20Zero--Dep%20Inline%20PTX-2563EB.svg" alt="Python 3.9+ Zero-Dep" /></a>
  <a href="docs/SAFETY.md"><img src="https://img.shields.io/badge/Safety-Zero--Flash%20%7C%20Zero--SBE-059669.svg" alt="Zero-Flash Zero-SBE" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" /></a>
</p>

**Comprehensive hardware diagnostics, Zero-SBE HBM2 silicon-yield cliff prober, zero-flash unlock suite, and real-time thermal/ECC guard for NVIDIA Tesla V100 (GV100).**

- **Zero external Python dependencies** — pure Python stdlib (`>=3.9`) + `ctypes` (`libcuda.so.1`) with inline SM 7.0 PTX kernels (no `nvcc`, PyTorch, or CuPy needed).
- **Zero SPI flash writes** — every unlock is volatile and reversible; a reboot cleanly restores the factory EEPROM.
- **Zero proprietary firmware blobs** — Soft-vBIOS reads each GPU's BAR0 PROM (`0x300000`) read-only, preserves 100% of InfoROM/ECC/retired-page tables, and validates every byte.

**Jump to:** [Quick Start](#quick-start) · [Diagnostics (`check`)](#1-10-point-hardware--unlock-readiness-diagnostics-check--status) · [HBM2 Cliff Prober (`probe`)](#2-zero-sbe-hbm2-silicon-yield-cliff-prober-probe) · [Unlock Suite](#3-complete-v100-unlock-suite-safety-tiered-zero-flash) · [Watchdog (`guard`)](#4-real-time-thermal--zero-sbe-ecc-watchdog-guard--install) · [Docs](#documentation)

> [!WARNING]
> **Hardware & Overclocking Safety Disclaimer (Use at Your Own Risk)**: Modifying GPU power limits, voltage/frequency curves, or HBM2 memory clocks operates outside NVIDIA factory specifications and is performed **strictly at your own risk** (no warranty). Always:
> 1. Probe each individual GPU's silicon limit on an idle card (`sudo volta-doctor probe cliff --card <BDF> --guard-band 3`) and **keep `sudo volta-doctor guard --sbe-trip 1` (or `volta-doctor-guard.service`) active** whenever running above stock `877.5 MHz` HBM2 (`67°C × 2` soft / `70°C × 3` or `75°C` hard restore) or above stock power caps (`72°C × 2` soft / `76°C` hard power-limit cut; see §4 below).
> 2. Respect **Full-VRAM (`12+ GB`) vs Half-VRAM (`~6 GB`) HBM2 ceilings**: full-framebuffer 24/7 LLM serving activates all upper HBM2 FBPA banks at higher sustained memory junction temperatures and must use `probe cliff`'s conservative `recommended_ndiv` (**`3` NDIV steps below the detected cliff, or `4` if retired pages exist**), whereas PCIe V100 cards remain permanently hard-locked at `<= 250 W` to protect single 8-pin power connectors.
> 3. Restore stock baseline clocks (`sudo volta-doctor restore all`) after benchmarking; if adjusting an un-tripped card's idle power limit manually, target that specific PCI BDF (`sudo nvidia-smi -i <BDF> -pl <WATTS>`) so `guard`-throttled cards (`160–180 W`) are never raised. Read **[docs/SAFETY.md](docs/SAFETY.md)** in full before applying any unlock.

> **Real-World Volta `sm_70` LLM Ecosystem (`1,002.26 tok/s` Single-Stream on V100)**: `volta-doctor`'s per-card Zero-SBE HBM2 cliff prober and zero-flash Soft-vBIOS (with a stock `300 W` SXM2 power limit) power the **[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)** ([PR #29](https://github.com/wjsghk7664/VoltaXceed/pull/29)) + **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** showcase on `6× Tesla V100-SXM2-16GB`, achieving **`1,002.26 tok/s` single-stream (`886.28 tok/s` 100% strict lossless `--no-relax`)** and **`2,356.96 tok/s` `C=16` steady (`2,458.69 tok/s` overlap)** on [`Qwen4-35B-A3B-KO VTQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) with **`ECC DBE = 0, SBE = 0`** across every run.

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/wjsghk7664/volta-doctor.git
cd volta-doctor
sudo pip3 install --no-build-isolation .

# Or run directly without installing:
PYTHONPATH=src sudo -E python3 -m volta_doctor.cli --help
```

### 2. Recommended Workflow (Check → Probe → Apply → Verify → Guard)

```bash
# 1. Read-only comprehensive diagnostics (safe under live workloads)
sudo volta-doctor check
sudo volta-doctor check --markdown --redact --out report.md

# 2. Find each card's Zero-SBE HBM2 silicon-yield cliff & write guard-banded config (target GPU must be idle!)
sudo volta-doctor probe cliff --card 0000:c6:00.0 --duration 90 --guard-band 3 --write-conf

# 3. Dry-run & apply Tier 1 conservative Soft-vBIOS (1912 MHz / stock VFE; stage with 0 GPU clients)
sudo volta-doctor apply vbios --dry-run
sudo volta-doctor apply vbios --save-cache

# 4. Verify 4-kernel compute & HBM2 integrity gate
sudo volta-doctor probe gate

# 5. Install systemd persistence + Zero-SBE thermal/ECC guard daemon
sudo volta-doctor install --sbe-trip 1 --sbe-action restore

# 6. Instant volatile rollback at any time
sudo volta-doctor restore all
```

---

## Feature Overview

### 1. 10-Point Hardware & Unlock-Readiness Diagnostics (`check` / `status`)

- **GPU & BAR0 Identity**: `PMC_BOOT_0 == 0x140000A1` canary, live VID PWM rail voltage, NAFLL `M`-dividers, 16-FBPA HBM2 PLL `NDIV`, and 8-PLL 36-bit hardware-metered DRAM frequency.
- **VBIOS & Driver WAR Detection**: Reads native BIT `'i'` changelist & board SKU from BAR0 PROM.
  - Auto-detects NVIDIA RM's hardcoded 300 W WAR (`_nv051723rm`, `G5030201 CL < 22,687,965` on `88.00.13.00.02`).
- **ECC & Silicon Health Grading (`A / B / C / D`)**: Tracks volatile/aggregate SBE & DBE, retired/pending pages, and recommends safe starting NDIV rungs.
- **Fleet Cooling Skew Detection**: Flags GPUs running `>= +10°C` hotter than same-SKU peers (catching dried TIM or poor waterblock contact).
- **Interconnect & Error Audit**: PCIe Gen/Width, `MaxPayload`, `MaxReadReq`, `ExtTag`, `Relaxed Ordering`, BAR1, NVLink 2.0 speeds, per-BDF `dmesg` PCIe AER, and NVRM `Xid` counts.
- **Silicon Binning Inspector**: Read-only fuse audit showing active SMs (e.g., `80/84`), software-binned vs physically defective TPCs, FP64 fuse, and security fuse state.
- **Shareable Output**: Terminal table, `--json`, `--markdown`, and `--redact` (scrubs serials, UUIDs, fingerprints, and hostname).

### 2. Zero-SBE HBM2 Silicon-Yield Cliff Prober (`probe`)

Short sequential copy tests miss marginal HBM2 clocks that fail hours later under real LLM inference. `volta-doctor probe` attacks HBM2 timing margins directly via inline SM 7.0 PTX:

- **Multi-Pattern Full-VRAM Sweep (~80% VRAM)**: SSO `0xAAAAAAAA/0x55555555`, byte-lane crosstalk `0x00FF00FF/0xFF00FF00`, and address-hashed PRNG / inverted PRNG.
- **Random Bank-Conflict Hammer (`mem_bank_hammer`)**: Bijective 1.3 MiB coprime strides with `ld.global.cv` + `st.global.wt` thrashing `tRC`/`tFAW` across all 32 FBPA subpartitions.
- **Pulsed `di/dt` Voltage-Droop Stress**: Rapid `0% <-> 100%` Tensor Core HMMA bursts interleaved with HBM2 readback.
- **Zero-SBE Automated Cliff Finder (`probe cliff`)**:
  - Steps `NDIV` upward while polling DRAM SBE/DBE at 1 Hz, **aborting immediately on first `SBE >= 1`** and restoring safe clocks.
  - Writes a **24/7 guard-band (`cliff - 3`, or `cliff - 4` with retired pages)** into `/etc/volta-doctor/hbm.conf`.
- **4-Kernel Bit-Exact Compute Gate (`probe gate`)**: Deterministic FP32 reflection chain, HMMA, L2/XBAR 2 MiB bandwidth, and ECC/Xid check.

### 3. Complete V100 Unlock Suite (Safety-Tiered, Zero-Flash)

| Tier | Feature | Command | Risk & Requirements |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Safe 24/7)** | Per-GPU Soft-vBIOS (`1912 MHz` SM, stock VFE/derating, stock PL or `350 W` on `4F` SXM2; **PCIe locked `250 W`**) | `volta-doctor apply vbios --save-cache` | Zero-flash, zero-`rmmod`, 100% InfoROM/ECC preserved (`4F.00.09`, `13.00.02`, `7E.00.03`) |
| **Tier 1 (Safe 24/7)** | Per-Card HBM2 PLL `NDIV` (`65..82`, `877.5..1107.0 MHz`, idle-only upward step) | `volta-doctor apply hbm` | Pair with `probe cliff` guard-band & `guard` daemon |
| **Tier 1 (Safe 24/7)** | Max Application Clock Lock & Persistence Mode | `volta-doctor apply app-clock` | Safe |
| **Tier 2 (High-Power)** | SXM2 High-Power (`351..380 W` max on `4F`; **PCIe permanently capped `250 W`**) | `volta-doctor apply vbios --pl 380 --allow-high-power --i-understand-risk` | Dedicated liquid cooling, server VRM/carrier cooling, `guard` daemon required |
| **Tier 2 (VFE/Clock)** | Boost Ceiling (`1912..2500 MHz`) & Conservative VFE Lift (`mild 1.100 V` / `high 1.125 V`) | `volta-doctor apply vbios --clock 2100 --vfe mild --i-understand-risk` | Liquid cooling required; factory rail/thermal invariants preserved |
| **Tier 3 (Experimental)** | AVFS NAFLL `M` Tuning (`sm 25..27`, `xbar0`/`xbarE`/`video 23..27`) & HBM2 `NDIV 83..84` (up to `1134 MHz`) | `volta-doctor apply nafll --card <BDF> --domain xbar0=24 --i-understand-risk` | Idle-only; `sm M < 27` can hang on `P0 -> P8`; Soft-vBIOS preferred for 24/7 |

- **Hard Safety Invariants**: PCIe cards are permanently capped at **250 W**; VFE lift never exceeds **`1.125 V`** or stock **`-1,093.75 uV/°C`** thermal derating.

### 4. Real-Time Thermal & Zero-SBE ECC Watchdog (`guard` / `install`)

- **Dual Thermal Sensors (`max(temp_gpu_c, temp_hbm_c)`)**: Monitors both GPU die and HBM2 junction temperature by immutable PCI BDF (`-i 0000:xx:00.0`).
- **Covers HBM2 & Power Unlocks**:
  - **HBM2-unlocked (`> 900 MHz`)**: `>= 67°C` soft throttle (`180 W`, auto-clears `<= 58°C`), `>= 70°C × 3` or `>= 75°C` hard restore to `877.5 MHz`.
  - **Power-unlocked (`> 300 W` SXM2 / `> 250 W` PCIe)**: `72°C` soft throttle, `76°C` hard cut to stock power limit.
- **Zero-SBE Default (`--sbe-trip 1`)**: Catches HBM2 margin breaches before uncorrectable DBE (`Xid 48`) crashes jobs.
  - `--sbe-action restore` *(default)*: Immediately restores `877.5 MHz` + lowers power limit and latches `TRIPPED_ECC`.
  - `--sbe-action stepdown`: Drops HBM2 by `-2 NDIV` (`-27 MHz`) on first SBE and hard-restores `877.5 MHz` on second SBE or any DBE.
- **One-Command `systemd` Persistence (`install` / `uninstall`)**:
  - Installs `volta-doctor-vbios.service` (`Before=nvidia-persistenced.service`), `volta-doctor-hbm.service`, and `volta-doctor-guard.service`.

---

## Documentation

- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — GV100 BAR0 HBM2 PLL, per-GPU procfs Soft-vBIOS, RM `88.00.13.00.02` 300 W WAR, VFE presets, NAFLL domains, and HBM2 yield physics.
- **[docs/SAFETY.md](docs/SAFETY.md)** — Safety tiers, forbidden BAR0 windows, GPU-swap cache protection, and recovery procedures.

---

## License

MIT License — see [LICENSE](LICENSE). Hardware modifications and overclocking are performed strictly at your own risk; see [docs/SAFETY.md](docs/SAFETY.md).
