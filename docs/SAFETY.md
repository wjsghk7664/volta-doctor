# Safety Model, Guardrails & Recovery

`volta-doctor` is engineered with a **zero-hardware-damage-first** philosophy: every electrical, thermal, voltage, and MMIO ceiling is enforced in code so neither accidental flags nor misconfigured files can brick a GPU, melt a power connector, or silently disable silicon protections.

## Hard Safety Invariants (Always Enforced)

1. **Zero Physical SPI Flash Writes & Strict BAR0 Write Whitelist:**
   - `volta-doctor` never erases or writes GPU EEPROM/SPI flash. Soft-vBIOS overrides live exclusively in kernel driver RAM via `/proc/driver/nvidia/gpus/<BDF>/registry`.
   - `GuardedBar0.wr()` enforces an explicit hardware write whitelist (`ALLOWED_BAR0_WRITE_OFFSETS = {0x98BC98, 0x132A04, 0x136404, 0x136E04, 0x136604}` — HBM2 PLL broadcast register + 4 NAFLL post-divider registers ONLY). Any write to SPI flash, VRM/PWM controllers, I2C buses, or fuse registers is physically rejected in code.
2. **Forbidden BAR0 Read Window Guard:** `GuardedBar0` unconditionally refuses any read inside `[0x988000, 0x98C000)` (where write-only `0x98BC98` resides) to prevent GV100 PRI ring poisoning.
3. **`PMC_BOOT_0 == 0x140000A1` Canary + V100 PCI ID Allowlist:** Verified before and after every BAR0 read, write, PROM slice, and PLL switch. Non-V100 GPUs (and factory-1107 MHz `V100S`, Titan V, Quadro GV100) are refused before BAR0 is opened writable.
4. **Hard Electrical & Silicon Voltage Ceilings:**
   - **PCIe V100 (`88.00.7E.00.03`): permanently hard-capped at `250 W`.** Single 8-pin PCIe power connectors (`150 W` spec) + PCIe slot (`75 W`) + passive heatsinks cannot safely sustain `> 250 W`.
   - **SXM2 V100 (`88.00.4F.00.09`): `350 W` safe / `380 W` opt-in hard ceiling** (protects SXM2-to-PCIe carrier boards, VRMs, and power harnesses).
   - **SXM2 V100 (`88.00.13.00.02`): `300 W` hard cap** (respects NVIDIA RM `_nv051723rm` hardware workarounds without spoofing BIT `'i'` changelist).
   - **Factory Voltage & Thermal-Derating Invariants:** Opt-in VFE presets (`mild = 1.100 V`, `high = 1.125 V` on `4F`) **never exceed NVIDIA's factory `eq2 = 1.125 V` / `rail_max = 1.175 V` rail ceilings and never weaken the factory `-1,093.75 uV/°C` thermal voltage derating slope.** Over-voltage / reduced-derating curves (e.g., `> 1.125 V`) are intentionally excluded.
5. **Live GPU-Swap Cache Protection & ROM Binary Verification:**
   - Before any cached Soft-vBIOS blob is staged, `apply_vbios_plan()` reads the **live GPU's PROM version + InfoROM tail SHA-256 fingerprint (`0x3E400..0x50000`)** and rejects the cache if a different physical card was moved into that PCIe slot.
   - Every ROM is validated for PCI `0x55AA` magic, binary BIT `'B'` version header, exact stock byte assertions, and zero-sum checksum blocks before patching. Cached blobs are written `0o600`.
   - Config files (`/etc/volta-doctor/vbios.conf`) never silently bypass risk gates: opt-in `> 350 W`, `> 1912 MHz`, or VFE curve lift require explicit `I_UNDERSTAND_RISK=YES` (and `ALLOW_HIGH_POWER=YES`) in the file or via CLI flags.
6. **Downward-Only Live HBM2 Switching:** Raising HBM2 `NDIV` strictly requires an idle GPU (0 compute processes, `<= 5%` util, `<= 64 MiB` used). Emergency `force_live=True` is permitted **only when stepping downward or restoring stock `877.5 MHz`**.
7. **Dual GPU+HBM Temperature & Power-Unlock Guard:** `volta-doctor guard` and `probe` monitor `max(temp_gpu_c, temp_hbm_c)` (never ignoring HBM2 memory junction temp), guard power-unlocked cards even at stock HBM clocks (`72°C` soft / `76°C` hard PL cut), enforce safe thermal threshold bounds (`<= 80°C`), and address GPUs strictly by PCI BDF.
8. **ECC Health Gate & No Physical Fuse Modification:** Hardware fuse inspection in `check` is strictly read-only. Both `hbm` and `probe` refuse cards with active volatile DBE (`> 0`) or `retired_pages.pending == Yes`.

## Safety Tiers

- **Tier 1 (Default / 24/7 Recommended):**
  - Native Soft-vBIOS `1912 MHz` ceiling, 100% stock VFE voltage curve, stock PL (or `350 W` on liquid-cooled `88.00.4F.00.09` SXM2; PCIe hard-locked at `250 W`).
  - Guard-banded HBM2 `NDIV` validated via `probe cliff` (`cliff - 3..4` steps, typically `1026–1080 MHz`).
  - `volta-doctor guard` active with `--sbe-trip 1` (Zero-SBE) and dual GPU+HBM thermal protection (`67°C` soft / `70°C` hard).
- **Tier 2 (Opt-In High-Power / VFE, `--i-understand-risk`):**
  - High-power SXM2 PL (`351..380 W` max on `4F` with `--allow-high-power`), extended SM boost ceiling (`1912..2500 MHz`), and conservative VFE curve lift (`mild = 1.100 V` / `high = 1.125 V` on `4F`, preserving factory `-1,093.75 uV/°C` thermal derating and `1.125 V` `eq2` / `1.175 V` `rail_max` caps).
  - Requires robust liquid cooling, VRM cooling, and sufficient PSU headroom.
- **Tier 3 (Experimental, `--i-understand-risk`):**
  - Idle-only NAFLL `M`-divider tuning (`sm`: `25..27`, `xbar0`/`xbarE`/`video`: `23..27`, verified against `0xB901` register header) and experimental HBM2 `NDIV` (`83..84`, `1120.5..1134.0 MHz`).
  - Known risk: `sm` NAFLL `M < 27` can wedge a GPU on `P0 -> P8` idle transitions.

## Recovery Procedures

| Situation | Recovery Command / Action |
|---|---|
| Restore HBM2, NAFLL, and app clocks immediately | `sudo volta-doctor restore all` |
| Remove Soft-vBIOS override | `sudo volta-doctor uninstall` (or disable `volta-doctor-vbios.service`) + reboot |
| Clear an HBM2 DBE (`Xid 48`) / pending page retirement | Stop GPU workloads, `sudo volta-doctor restore hbm --card <BDF>`, then `sudo nvidia-smi --gpu-reset -i <BDF>` (or reboot) |
| Recover from experimental NAFLL `0xBAD00100` hang | `sync` followed by host reboot / BMC power cycle (Soft-vBIOS + NAFLL are 100% volatile) |
