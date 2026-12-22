# Architecture & Hardware Mechanics

`volta-doctor` operates directly on NVIDIA Volta (`GV100` / Tesla V100) Linux hosts using three low-level mechanisms:

- Verified read-only BAR0 introspection
- Per-GPU procfs VBIOS overrides
- Inline SM 7.0 PTX CUDA kernels

## 1. Per-GPU Zero-Flash, Zero-`rmmod` Soft-vBIOS (`vbios.py`)

NVIDIA's Linux kernel module (`nv-procfs.c`) exposes a per-GPU binary registry interface at:

```text
/proc/driver/nvidia/gpus/<BDF>/registry
```

Write `b"vbios=" + <327,680-byte native payload>` while a GPU has `0` open clients (before `nvidia-persistenced` starts at boot, or after `-pm 0`):

- Instructs `rm_write_registry_binary()` to load the override image on the next adapter initialization for **that single GPU alone**.
- Requires zero SPI flash writes, zero `rmmod`, and zero PCIe hot-reset.

### Native Per-Card Patching (Preserving InfoROM & ECC)

Cross-loading a different VBIOS version (e.g., `88.00.4F.00.09` onto an `88.00.13.00.02` card) breaks InfoROM/ECC (`[N/A]`).

Specifically, `4F` places the InfoROM JFFS partition at `0x3F600` (`+4 KiB` offset from `13`'s `0x3E600`).

To preserve InfoROM and ECC, `volta-doctor` patches each GPU's native ROM in place:

- Reads **each GPU's own BAR0 PROM (`0x300000`, 320 KiB)** twice with retry verification.
- Validates strict stock byte assertions and patches only the requested coordinates for that exact ROM family.
- Recomputes all prefix zero-sum checksum tails in ascending order.
- Fingerprints the card's InfoROM tail (`0x3E400..0x50000`) in `manifest.json` so physically swapping GPUs invalidates stale caches automatically.

| Native VBIOS | SKU | Clock Table Base | Power Policy Offset | Stock / Safe / Opt-In Max PL | Checksum Tails | VFE Curve Lift (`<= 1.125 V`, stock derating) |
|---|---|---|---|---|---|---|
| `88.00.4F.00.09` | V100-SXM2-16GB | `0x30B00` | `0x32A8F` (Entry 4, `type=0x04`) | `300 / 350 / 380 W` | `0x0E3FF, 0x3DDFF` | Supported (`mild` `1.100 V`, `high` `1.125 V`) |
| `88.00.13.00.02` | V100-SXM2-16GB | `0x30500` | `0x3240A` (Entry 2, `type=0x01`) | `300 / 300 / 300 W` *(RM WAR)* | `0x0E5FF, 0x3D7FF, 0x3E3FF` | Not enabled |
| `88.00.7E.00.03` | V100-PCIE-32GB | `0x32300` | `0x3428B` (Entry 2, `type=0x01`) | `250 / 250 / 250 W` *(8-pin hard cap)* | `0x0E3FF, 0x3FFFF, 0x411FF` | Not enabled |

### Why `88.00.13.00.02` Is Clamped at 300 W

On `G5030201` boards with early VBIOS changelist `CL < 22,687,965` (`88.00.13.00.02` has `CL = 22,386,146`, whereas `88.00.4F.00.09` has `CL = 23,797,866`):

- **RM driver workaround (`_nv051723rm`):** Deletes `P[11] Entry[tgpPolicyIdx]` and injects a hardcoded `100 W / 300 W / 300 W` policy in kernel RAM.
- **Why BIT `'i'` spoofing is unsafe:** Spoofing the changelist would also disable RM's hardware workarounds for:
  - `VoltRail` (`CL < 22,662,859`)
  - `Power Sensor` (`CL < 22,687,965`)
  - `Thermal` (`CL < 22,689,242`)
- **`volta-doctor` policy:** Cleanly enforces a `300 W` ceiling on `88.00.13.00.02` while unlocking its full `1912 MHz` SM boost ceiling and preserving `100%` ECC.

---

## 2. Direct HBM2 PLL `NDIV` Control & Hardware Metering (`hbm.py`)

Tesla V100 HBM2 frequency is governed by 16 FBPA PLLs sharing a 27 MHz reference with `MDIV=2, PLDIV=1`:

$$f_{\text{HBM2}} = \frac{27\text{ MHz}}{2} \times \text{NDIV} = 13.5 \times \text{NDIV}\text{ MHz}$$

- Stock V100: `NDIV = 65` (`877.5 MHz`)
- Tesla V100S factory spec: `NDIV = 82` (`1107.0 MHz`, `+26.2%`)
- **Programming & metering sequence:**
  - Writes the updated coefficient to broadcast register `0x98BC98` (**write-only** — reading `[0x988000, 0x98C000)` poisons the GV100 PRI ring and is blocked by `GuardedBar0`).
  - Polls `CFG_PLL_LOCK` (`bit 5`) across all 16 FBPAs (`0x903C90 + i * 0x4000`) and verifies readback at `0x903C98 + i * 0x4000`.
  - Meters true frequency across all 8 36-bit DRAM cycle counters (`0x130034 / 0x130038`, stride `0x100`).

---

## 3. HBM2 Silicon-Yield Physics & Zero-SBE Cliff Probing (`probe.py` / `ptx_kernels.py`)

HBM2 PLL `NDIV` scaling keeps DRAM timing parameters (`tRCD`, `tRP`, `tRAS`, `tFAW`, `tRFC`) fixed in clock cycles, compressing real-time nanosecond margins linearly as frequency rises.

Near a card's silicon cliff:

- **Delayed sequential errors:** Sequential copy tests often pass for minutes because bit-error rates (BER) sit around $10^{-15}$.
  - Surfacing errors requires $> 10^{15}\text{–}10^{16}$ bits or worst-case SSN/row-miss/droop conditions.
- **Silent SBE masking:** SECDED ECC silently corrects 1-bit errors (SBE), hiding impending instability.
  - A 2-bit error (DBE / `Xid 48`) eventually triggers dynamic page retirement and terminates running processes.

`volta-doctor probe cliff` therefore combines:

1. Full-VRAM SSO (`0xAAAA/0x5555`), byte-lane crosstalk (`0x00FF/0xFF00`), and address-hashed PRNG sweeps;
2. Bijective 1.3 MiB coprime-stride cache-bypassing bank-conflict hammering (`ld.global.cv` / `st.global.wt`);
3. Pulsed `0% <-> 100%` Tensor Core HMMA bursts to induce `di/dt` voltage droop;
4. Strict **Zero-SBE fail-fast** (1 Hz NVML polling) and automatic **3–4 NDIV guard-band subtraction** (`-40.5` to `-54 MHz` below cliff) for 24/7 stability.

---

## 4. AVFS NAFLL Post-Divider `M` Tuning (`nafll.py`, Tier 3 Experimental)

GV100 exposes per-domain NAFLL post-dividers in the low byte of `+0x04` (stock `M = 27`, upper 16-bit header `0xB901`):

- **Domain registers:** `sm` (`0x132A04`), `xbar0` (`0x136404`), `xbarE` (`0x136E04`), and `video` (`0x136604`).
- **Frequency scaling:** Lowering `M` (`sm >= 25`, non-SM `>= 23`, idle-only) scales effective frequency by `27 / M` at the existing rail voltage.
- **Stability caveat:** Lowering `sm` `M < 27` can wedge some GPUs during `P0 -> P8` idle transitions when compute processes exit.
- **Risk gate:** `volta-doctor` gates NAFLL tuning behind `--i-understand-risk` and recommends native Soft-vBIOS for 24/7 operation.
