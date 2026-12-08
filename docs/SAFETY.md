# Safety Model, Guardrails & Recovery

## Hard Safety Invariants (Always Enforced)

1. **Zero Physical SPI Flash Writes:** `volta-doctor` never erases or writes GPU EEPROM/SPI flash. Soft-vBIOS overrides live exclusively in kernel driver memory via `/proc/driver/nvidia/gpus/<BDF>/registry`.
2. **Forbidden BAR0 Window Guard:** `GuardedBar0` unconditionally refuses any read inside `[0x988000, 0x98C000)` (where write-only `0x98BC98` resides) to prevent GV100 PRI ring poisoning.
3. **`PMC_BOOT_0 == 0x140000A1` Canary:** Verified before and after every BAR0 read, write, PROM slice, and PLL switch. Any mismatch aborts immediately.
4. **GPU-Swap Cache Protection:** Soft-vBIOS cache entries store each card's `pci_id`, `ver`, `pl_w`, `clock_mhz`, `vfe_preset`, SHA-256 digest, and InfoROM tail fingerprint (`0x3E400..0x50000`) so swapping a GPU into the same PCIe slot invalidates stale caches.
5. **No Physical Fuse / 84-SM Modification:** Hardware fuse inspection in `volta-doctor check` is strictly read-only.
6. **ECC Health Gate:** `hbm` refuses overclocking any card with active volatile DBE (`> 0`) or `retired_pages.pending == Yes`.

## Safety Tiers

- **Tier 1 (Default / 24/7 Recommended):**
  - Native Soft-vBIOS `1912 MHz` ceiling, 100% stock VFE voltage curve, stock PL (or `350 W` on liquid-cooled `88.00.4F.00.09` SXM2).
  - Guard-banded HBM2 `NDIV` validated via `probe cliff` (`cliff - 3..4` steps, typically `1026–1080 MHz`).
  - `volta-doctor guard` active with `--sbe-trip 1` (Zero-SBE) and thermal protection (`67°C` soft / `70°C` hard).
- **Tier 2 (Opt-In Extreme, `--i-understand-risk`):**
  - High-power PL (`> 350 W` SXM2 up to `450 W`, `> 250 W` PCIe up to `300 W`), extended SM boost ceiling (`> 1912 MHz` up to `2500 MHz`), and VFE voltage curve presets (`mild`, `high`, `ladp20` on `4F`).
  - Requires robust liquid cooling, VRM cooling, and sufficient PSU headroom.
- **Tier 3 (Experimental, `--i-understand-risk`):**
  - Live NAFLL `M`-divider tuning (`M < 27`) and HBM2 `NDIV > 82` (`> 1107 MHz`).
  - Known risk: `sm` NAFLL `M < 27` can wedge a GPU on `P0 -> P8` idle transitions.

## Recovery Procedures

| Situation | Recovery Command / Action |
|---|---|
| Restore HBM2, NAFLL, and app clocks immediately | `sudo volta-doctor restore all` |
| Remove Soft-vBIOS override | `sudo volta-doctor uninstall` (or disable `volta-doctor-vbios.service`) + reboot |
| Clear an HBM2 DBE (`Xid 48`) / pending page retirement | Stop GPU workloads, `sudo volta-doctor restore hbm --card <BDF>`, then `sudo nvidia-smi --gpu-reset -i <BDF>` (or reboot) |
| Recover from experimental NAFLL `0xBAD00100` hang | `sync` followed by host reboot / BMC power cycle (Soft-vBIOS + NAFLL are 100% volatile) |
