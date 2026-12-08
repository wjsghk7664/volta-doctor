# Architecture & Hardware Mechanics

`volta-doctor` operates directly on NVIDIA Volta (`GV100` / Tesla V100) Linux hosts using verified read-only BAR0 introspection, per-GPU procfs VBIOS overrides, and inline SM 7.0 PTX CUDA kernels.

## 1. Per-GPU Zero-Flash, Zero-`rmmod` Soft-vBIOS (`vbios.py`)

NVIDIA's Linux kernel module (`nv-procfs.c`) exposes a per-GPU binary registry interface at:

```text
/proc/driver/nvidia/gpus/<BDF>/registry
```

Writing `b"vbios=" + <327,680-byte native payload>` while a GPU has 0 open clients (before `nvidia-persistenced` starts at boot, or after `-pm 0`) instructs `rm_write_registry_binary()` to load the override image on the next adapter initialization for **that single GPU alone** — requiring zero SPI flash writes, zero `rmmod`, and zero PCIe hot-reset.

### Native Per-Card Patching (Preserving InfoROM & ECC)
Cross-loading a different VBIOS version (e.g., `88.00.4F.00.09` onto an `88.00.13.00.02` card) breaks InfoROM/ECC (`[N/A]`) because `4F` places the InfoROM JFFS partition at `0x3F600` (`+4 KiB` offset from `13`'s `0x3E600`).

`volta-doctor` therefore reads **each GPU's own BAR0 PROM (`0x300000`, 320 KiB)** twice with retry verification, validates strict stock byte assertions, patches only the requested coordinates for that exact ROM family, recomputes all prefix zero-sum checksum tails in ascending order, and fingerprints the card's InfoROM tail (`0x3E400..0x50000`) in `manifest.json` so physically swapping GPUs invalidates stale caches automatically.

| Native VBIOS | SKU | Clock Table Base | Power Policy Offset | Stock / Safe / Opt-In Max PL | Checksum Tails | VFE Curve Lift (`<= 1.125 V`, stock derating) |
|---|---|---|---|---|---|---|
| `88.00.4F.00.09` | V100-SXM2-16GB | `0x30B00` | `0x32A8F` (Entry 4, `type=0x04`) | `300 / 350 / 380 W` | `0x0E3FF, 0x3DDFF` | Supported (`mild` `1.100 V`, `high` `1.125 V`) |
| `88.00.13.00.02` | V100-SXM2-16GB | `0x30500` | `0x3240A` (Entry 2, `type=0x01`) | `300 / 300 / 300 W` *(RM WAR)* | `0x0E5FF, 0x3D7FF, 0x3E3FF` | Not enabled |
| `88.00.7E.00.03` | V100-PCIE-32GB | `0x32300` | `0x3428B` (Entry 2, `type=0x01`) | `250 / 250 / 250 W` *(8-pin hard cap)* | `0x0E3FF, 0x3FFFF, 0x411FF` | Not enabled |

### Why `88.00.13.00.02` Is Clamped at 300 W
On `G5030201` boards with early VBIOS changelist `CL < 22,687,965` (`88.00.13.00.02` has `CL = 22,386,146`, whereas `88.00.4F.00.09` has `CL = 23,797,866`), NVIDIA's RM driver contains a hardcoded bug workaround (`_nv051723rm`) that deletes `P[11] Entry[tgpPolicyIdx]` and injects a `100 W / 300 W / 300 W` policy in kernel RAM. Spoofing the BIT `'i'` changelist would simultaneously disable RM's `VoltRail` (`CL < 22,662,859`), `Power Sensor` (`CL < 22,687,965`), and `Thermal` (`CL < 22,689,242`) hardware workarounds; therefore `volta-doctor` cleanly enforces a 300 W ceiling on `88.00.13.00.02` while still unlocking its full `1912 MHz` SM boost ceiling and preserving 100% ECC.

---

## 2. Direct HBM2 PLL `NDIV` Control & Hardware Metering (`hbm.py`)

Tesla V100 HBM2 frequency is governed by 16 FBPA PLLs sharing a 27 MHz reference with `MDIV=2, PLDIV=1`:

$$f_{\text{HBM2}} = \frac{27\text{ MHz}}{2} \times \text{NDIV} = 13.5 \times \text{NDIV}\text{ MHz}$$

- Stock V100: `NDIV = 65` (`877.5 MHz`)
- Tesla V100S factory spec: `NDIV = 82` (`1107.0 MHz`, `+26.2%`)
- Programming writes the updated coefficient to broadcast register `0x98BC98` (**write-only** — reading `[0x988000, 0x98C000)` poisons the GV100 PRI ring and is blocked in software by `GuardedBar0`), polls `CFG_PLL_LOCK` (`bit 5`) across all 16 FBPAs (`0x903C90 + i * 0x4000`), verifies readback at `0x903C98 + i * 0x4000`, and meters true frequency across all 8 36-bit DRAM cycle counters (`0x130034 / 0x130038`, stride `0x100`).

---

## 3. HBM2 Silicon-Yield Physics & Zero-SBE Cliff Probing (`probe.py` / `ptx_kernels.py`)

Because HBM2 PLL `NDIV` scaling keeps DRAM timing parameters (`tRCD`, `tRP`, `tRAS`, `tFAW`, `tRFC`) fixed in clock cycles, raising HBM2 frequency compresses real-time nanosecond margins linearly. Near a card's silicon cliff:
- Sequential copy tests often pass for minutes because bit-error rates (BER) around $10^{-15}$ require $> 10^{15}\text{–}10^{16}$ bits or worst-case SSN/row-miss/droop conditions to surface.
- SECDED ECC silently corrects 1-bit errors (SBE), hiding impending instability until a 2-bit error (DBE / `Xid 48`) triggers dynamic page retirement and terminates running processes.

`volta-doctor probe cliff` therefore combines:
1. Full-VRAM SSO (`0xAAAA/0x5555`), byte-lane crosstalk (`0x00FF/0xFF00`), and address-hashed PRNG sweeps;
2. Bijective 1.3 MiB coprime-stride cache-bypassing bank-conflict hammering (`ld.global.cv` / `st.global.wt`);
3. Pulsed `0% <-> 100%` Tensor Core HMMA bursts to induce `di/dt` voltage droop;
4. Strict **Zero-SBE fail-fast** (1 Hz NVML polling) and automatic **3–4 NDIV guard-band subtraction** (`-40.5` to `-54 MHz` below cliff) for 24/7 stability.

---

## 4. AVFS NAFLL Post-Divider `M` Tuning (`nafll.py`, Tier 3 Experimental)

GV100 exposes per-domain NAFLL post-dividers in the low byte of `+0x04` (`sm` `0x132A04`, `xbar0` `0x136404`, `xbarE` `0x136E04`, `video` `0x136604`, stock `M = 27`, upper 16-bit header `0xB901`). Lowering `M` (`sm >= 25`, non-SM `>= 23`, idle-only) scales effective frequency by `27 / M` at the existing rail voltage. Because lowering `sm` `M < 27` can wedge some GPUs during `P0 -> P8` idle transitions when compute processes exit, `volta-doctor` gates NAFLL tuning behind `--i-understand-risk` and recommends native Soft-vBIOS for 24/7 operation.
