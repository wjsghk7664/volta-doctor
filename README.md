# volta-doctor

**Comprehensive hardware diagnostics, Zero-SBE HBM2 silicon-yield cliff prober, zero-flash unlock suite, and real-time thermal/ECC guard for NVIDIA Tesla V100 (GV100).**

- **Zero external Python dependencies** — pure Python stdlib (`>=3.9`) + `ctypes` (`libcuda.so.1`) with inline SM 7.0 PTX kernels (no `nvcc`, PyTorch, or CuPy needed).
- **Zero SPI flash writes** — every unlock is volatile and reversible; a reboot cleanly returns the GPU to its untouched factory EEPROM.
- **Zero proprietary firmware blobs** — native Soft-vBIOS reads each GPU's own BAR0 PROM (`0x300000`) read-only, preserves 100% of per-card InfoROM/ECC/retired-page tables, and validates every byte before patching.

> [!WARNING]
> **Hardware & Overclocking Safety Disclaimer (Use at Your Own Risk)**: Modifying GPU power limits, voltage/frequency curves, or HBM2 memory clocks operates outside NVIDIA factory specifications and is performed **strictly at your own risk** (no warranty). Always:
> 1. Probe each individual GPU's silicon limit on an idle card (`sudo volta-doctor probe cliff --card <BDF> --guard-band 3`) and **keep `sudo volta-doctor guard --sbe-trip 1` (or `volta-doctor-guard.service`) active** whenever running above stock `877.5 MHz` HBM2 (`67°C × 2` soft / `70°C × 3` or `75°C` hard restore) or above stock power caps (`72°C × 2` soft / `76°C` hard power-limit cut; see §4 below).
> 2. Respect **Full-VRAM (`12+ GB`) vs Half-VRAM (`~6 GB`) HBM2 ceilings**: full-framebuffer 24/7 LLM serving activates all upper HBM2 FBPA banks at higher sustained memory junction temperatures and must use `probe cliff`'s conservative `recommended_ndiv` (**`3` NDIV steps below the detected cliff, or `4` if retired pages exist**), whereas PCIe V100 cards remain permanently hard-locked at `<= 250 W` to protect single 8-pin power connectors.
> 3. Restore stock baseline clocks (`sudo volta-doctor restore all`) after benchmarking; if adjusting an un-tripped card's idle power limit manually, target that specific PCI BDF (`sudo nvidia-smi -i <BDF> -pl <WATTS>`) so `guard`-throttled cards (`160–180 W`) are never raised. Read **[docs/SAFETY.md](docs/SAFETY.md)** in full before applying any unlock.

> **Real-World Volta `sm_70` LLM Ecosystem (`1,002.26 tok/s` Single-Stream on V100)**: `volta-doctor`'s per-card Zero-SBE HBM2 cliff prober and zero-flash Soft-vBIOS (with a stock `300 W` SXM2 power limit) power the **[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)** ([PR #29](https://github.com/wjsghk7664/VoltaXceed/pull/29)) + **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** showcase on `6× Tesla V100-SXM2-16GB`, achieving **`1,002.26 tok/s` single-stream (`886.28 tok/s` 100% strict lossless `--no-relax`)** and **`2,356.96 tok/s` `C=16` steady (`2,458.69 tok/s` overlap)** on [`Qwen4-35B-A3B-KO VTQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) with **`ECC DBE = 0, SBE = 0`** across every run.

---

## Feature Overview

### 1. 10-Point Hardware & Unlock-Readiness Diagnostics (`check` / `status`)
- **GPU & BAR0 Identity:** `PMC_BOOT_0 == 0x140000A1` canary, VID PWM live rail voltage, NAFLL `M`-dividers, 16-FBPA HBM2 PLL `NDIV`, and 8-PLL 36-bit hardware-metered DRAM frequency.
- **VBIOS & Driver WAR Detection:** Reads native BIT `'i'` build changelist & board SKU directly from BAR0 PROM; automatically detects NVIDIA RM's hardcoded 300 W power-policy WAR (`_nv051723rm`, `G5030201 CL < 22,687,965` on `88.00.13.00.02`).
- **ECC & Silicon Health Grading (`A / B / C / D`):** Tracks volatile/aggregate SBE & DBE, retired SBE/DBE/pending pages, and recommends safe starting NDIV rungs.
- **Fleet Cooling Skew Detection:** Flags outlier GPUs running `>= +10°C` hotter than same-SKU peers (catching dried TIM or poor waterblock contact before tuning).
- **Interconnect & Error Audit:** PCIe link Gen/Width, `MaxPayload`, `MaxReadReq`, `ExtTag`, `Relaxed Ordering`, BAR1 aperture, NVLink 2.0 link speeds, `dmesg` PCIe AER Correctable/Uncorrectable counts per BDF, and NVRM `Xid` counts.
- **Silicon Binning Inspector:** Read-only fuse audit showing active SMs (e.g., `80/84`), purely software-binned vs physically defective TPCs, FP64 speed fuse, and hardware security fuse state.
- **Shareable Output:** Terminal table, `--json`, `--markdown`, and `--redact` (scrubs serials, UUIDs, fingerprints, and hostname).

### 2. Zero-SBE HBM2 Silicon-Yield Cliff Prober (`probe`)
Short sequential copy benchmarks often miss marginal HBM2 clocks that fail hours later under real LLM inference. `volta-doctor probe` attacks HBM2 silicon timing margins directly using pure inline SM 7.0 PTX:
- **Multi-Pattern Full-VRAM Sweep (~80% VRAM):** SSO worst-case `0xAAAAAAAA/0x55555555`, byte-lane crosstalk `0x00FF00FF/0xFF00FF00`, and address-hashed PRNG / inverted PRNG.
- **Random Bank-Conflict & Row-Miss Hammer (`mem_bank_hammer`):** Bijective 1.3 MiB coprime lane strides using cache-bypassing `ld.global.cv` + write-through `st.global.wt` to thrash `tRC`/`tFAW` across all 32 FBPA subpartitions.
- **Pulsed `di/dt` Voltage-Droop Stress:** Rapid `0% <-> 100%` Tensor Core HMMA bursts interleaved with HBM2 readback to provoke substrate/interposer voltage droop.
- **Zero-SBE Automated Cliff Finder (`probe cliff`):** Steps `NDIV` upward on an idle GPU while polling volatile DRAM SBE/DBE at 1 Hz; **aborts immediately on the first `SBE >= 1`**, restores safe clocks, and computes a **24/7 guard-band target (`cliff - 3` NDIV, or `cliff - 4` if retired pages exist)** — optionally writing `/etc/volta-doctor/hbm.conf`.
- **4-Kernel Bit-Exact Compute Gate (`probe gate`):** Deterministic FP32 reflection chain, Tensor Core HMMA, L2/XBAR 2 MiB bandwidth, and ECC/Xid check.

### 3. Complete V100 Unlock Suite (Safety-Tiered, Zero-Flash)

| Tier | Feature | Command | Risk & Requirements |
|---|---|---|---|
| **Tier 1 (Safe 24/7)** | Native Per-GPU Soft-vBIOS (`1912 MHz` SM ceiling, 100% stock VFE voltage & thermal derating, stock PL or `350 W` on `4F` SXM2; **PCIe hard-locked at `250 W`**) | `volta-doctor apply vbios --save-cache` | Zero-flash, zero-`rmmod`, 100% ECC/InfoROM preserved (`88.00.4F.00.09`, `88.00.13.00.02`, `88.00.7E.00.03`) |
| **Tier 1 (Safe 24/7)** | Per-Card HBM2 PLL `NDIV` Unlock (`65..82`, `877.5..1107.0 MHz`, hardware-metered, idle-only upward switching) | `volta-doctor apply hbm` | Must be paired with `probe cliff` guard-band & `guard` daemon |
| **Tier 1 (Safe 24/7)** | Max Application Clock Lock & Persistence Mode | `volta-doctor apply app-clock` | Safe |
| **Tier 2 (Opt-In High-Power)** | High-Power SXM2 Unlock (`351..380 W` max on `4F`; **PCIe permanently capped at `250 W`** to protect single 8-pin connectors) | `volta-doctor apply vbios --pl 380 --allow-high-power --i-understand-risk` | Dedicated liquid cooling, server-grade VRM/carrier cooling, and `guard` daemon required |
| **Tier 2 (Opt-In VFE/Clock)** | Extended Boost Ceiling (`1912..2500 MHz`, TLVs + `slot14`) & Conservative VFE Curve Lift (`mild` `1.100 V` / `high` `1.125 V` on `4F`, **never exceeding factory `1.125 V` rail cap or weakening `-1,093.75 uV/°C` thermal derating**) | `volta-doctor apply vbios --clock 2100 --vfe mild --i-understand-risk` | Liquid cooling required; stock rail/thermal derating invariants preserved |
| **Tier 3 (Experimental)** | AVFS NAFLL Post-Divider `M` Tuning (`sm`: `25..27`, `xbar0`/`xbarE`/`video`: `23..27`) & Experimental HBM2 `NDIV` (`83..84`, up to `1134 MHz`) | `volta-doctor apply nafll --card <BDF> --domain xbar0=24 --i-understand-risk` | Idle-only; lowering `sm` M `< 27` can hang on `P0 -> P8` idle transitions; Soft-vBIOS is strongly preferred for 24/7 |

### 4. Real-Time Thermal & Zero-SBE ECC Watchdog (`guard` / `install`)
- Monitors **BOTH GPU die temperature (`temp_gpu_c`) AND HBM2 memory junction temperature (`temp_hbm_c`)**, acting on `max(temp_gpu_c, temp_hbm_c)` while addressing GPUs strictly by immutable PCI BDF (`-i 0000:xx:00.0`).
- Protects **BOTH** HBM2-unlocked cards (`> 900 MHz` metered HBM2) **AND** power-unlocked cards (`> 300 W` SXM2 / `> 250 W` PCIe even at stock `877.5 MHz` HBM2: soft-throttles at `72°C`, hard-cuts power limit to stock at `76°C`).
- **Zero-SBE default (`--sbe-trip 1`):** Catches HBM2 silicon-yield margin breaches before uncorrectable DBE (`Xid 48`) kills workloads.
- **Selectable ECC reaction (`--sbe-action`):**
  - `restore` (default): immediately restores `877.5 MHz` + lowers power limit and latches `TRIPPED_ECC`.
  - `stepdown`: drops HBM2 by `-2 NDIV` (`-27 MHz`) on first SBE and hard-restores `877.5 MHz` on any second SBE or DBE.
- **Two-Stage Thermal Guard (HBM-unlocked):** `>= 67°C` soft throttle (`180 W`, auto-clears `<= 58°C`), `>= 70°C × 3` or `>= 75°C` hard restore to `877.5 MHz`.
- **One-Command `systemd` Persistence (`install` / `uninstall`):** Installs `volta-doctor-vbios.service` (`Before=nvidia-persistenced.service`), `volta-doctor-hbm.service`, and `volta-doctor-guard.service` (disabling the guard alongside unlocks requires explicit `--i-understand-risk`).

---

## Installation

```bash
git clone https://github.com/wjsghk7664/volta-doctor.git
cd volta-doctor
sudo pip3 install --no-build-isolation .
# Or run directly without installing:
PYTHONPATH=src sudo -E python3 -m volta_doctor.cli --help
```

---

## Quickstart Workflow

```bash
# 1. Run read-only comprehensive diagnostics (safe to run under live workloads)
sudo volta-doctor check
sudo volta-doctor check --markdown --redact --out report.md

# 2. Find each card's Zero-SBE HBM2 silicon-yield cliff & save guard-banded config
#    (Run while target GPU is idle!)
sudo volta-doctor probe cliff --card 0000:c6:00.0 --duration 90 --guard-band 3 --write-conf

# 3. Dry-run & apply Tier 1 conservative Soft-vBIOS (1912 MHz / stock VFE)
#    Stage while GPUs have 0 clients (or via systemd Before=nvidia-persistenced.service on boot)
sudo volta-doctor apply vbios --dry-run
sudo volta-doctor apply vbios --save-cache

# 4. Verify 4-kernel compute & HBM2 integrity gate
sudo volta-doctor probe gate

# 5. Install systemd persistence + Zero-SBE guard daemon
sudo volta-doctor install --sbe-trip 1 --sbe-action restore

# 6. Instant volatile rollback at any time
sudo volta-doctor restore all
```

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Hardware mechanics: GV100 BAR0 HBM2 PLL, per-GPU procfs Soft-vBIOS, NVIDIA RM `88.00.13.00.02` 300 W WAR, VFE presets, NAFLL domains, and HBM2 yield physics.
- [docs/SAFETY.md](docs/SAFETY.md) — Safety tiers, forbidden BAR0 windows, GPU-swap cache protection, and recovery procedures.

## License

MIT License — see [LICENSE](LICENSE). Hardware modifications and overclocking are performed strictly at your own risk; see [docs/SAFETY.md](docs/SAFETY.md).
