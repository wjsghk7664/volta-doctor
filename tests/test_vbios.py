import struct
import tempfile
import unittest
from pathlib import Path

from volta_doctor.constants import (
    PROM_READ_LEN,
    STOCK_4F_THERMAL_DERATING_UV_C,
    VBIOS_SPECS,
)
from volta_doctor.vbios import (
    VbiosPlanEntry,
    load_cached_payload,
    parse_vbios_metadata,
    patch_native_prom,
    read_vbios_conf,
    save_cached_payload,
)


def make_synthetic_prom(ver: str, cl: int = 23_797_866, project: str = "G5030201", tail_seed: int = 0x11) -> bytes:
    spec = VBIOS_SPECS[ver]
    buf = bytearray(b"\xFF" * PROM_READ_LEN)
    buf[0xC1 : 0xC1 + len(ver)] = ver.encode("ascii")

    # Minimal BIT table with 'B' (binary version) and 'i' (build CL / project) tokens
    buf[0x1B0:0x1B6] = b"\xFF\xB8BIT\x00"
    buf[0x1B8] = 12  # hdr_sz
    buf[0x1B9] = 6   # tok_sz
    buf[0x1BA] = 2   # tok_cnt
    struct.pack_into("<BBHH", buf, 0x1BC, ord("B"), 2, 0x10, 0x380)
    struct.pack_into("<BBHH", buf, 0x1C2, ord("i"), 2, 0x60, 0x3A0)
    bit_b = bytes.fromhex(spec["bit_b_ver_hex"])
    buf[0x380 : 0x380 + len(bit_b)] = bit_b
    struct.pack_into("<I", buf, 0x3A0 + 0x07, cl)
    buf[0x3A0 + 0x0F : 0x3A0 + 0x17] = b"03/26/18"
    buf[0x3A0 + 0x34 : 0x3A0 + 0x3C] = project.encode("ascii")

    # Populate all stock asserts (includes 0x55AA ROM magic & binary BIT 'B' version header)
    for _name, off, hex_s in spec["asserts"]:
        raw = bytes.fromhex(hex_s)
        buf[off : off + len(raw)] = raw
    for _name, off, hex_s in spec.get("vfe_asserts", []):
        raw = bytes.fromhex(hex_s)
        buf[off : off + len(raw)] = raw

    buf[0x3F000] = tail_seed
    for tail in spec["vn_tails"]:
        buf[tail] = (-sum(buf[:tail])) & 0xFF
    return bytes(buf)


class TestVbiosPatching(unittest.TestCase):
    def test_conservative_patch_all_three_families(self):
        for ver, spec in VBIOS_SPECS.items():
            raw = make_synthetic_prom(ver)
            patched, info = patch_native_prom("0000:c6:00.0", spec["pci_id"], raw)
            self.assertEqual(info["ver"], ver)
            self.assertEqual(info["clock_mhz"], 1912)
            self.assertEqual(info["pl_w"], spec["stock_pl_w"])
            self.assertIsNone(info["vfe_preset"])
            for tail in spec["vn_tails"]:
                self.assertEqual(sum(patched[: tail + 1]) & 0xFF, 0)
            base = spec["clock_base"]
            self.assertEqual(struct.unpack_from("<H", patched, base + 0x23)[0], 478)
            for rel in (0x6E, 0x97, 0xC0, 0xE9):
                w, q = struct.unpack_from("<HH", patched, base + rel)
                self.assertEqual(w & 0x7FFF, 1912)
                self.assertEqual(q, 478)

    def test_power_limit_hard_safety_ceilings(self):
        # SXM2 4F: 350W safe, 380W opt-in max, >380W ALWAYS rejected
        raw_4f = make_synthetic_prom("88.00.4F.00.09")
        patched_350, info_350 = patch_native_prom("0000:c6:00.0", "10de:1db1", raw_4f, target_pl_w=350)
        self.assertEqual(info_350["pl_w"], 350)
        self.assertEqual(struct.unpack_from("<II", patched_350, 0x32A8F), (350000, 350000))

        # >350W rejected without allow_high_power
        with self.assertRaises(ValueError):
            patch_native_prom("0000:c6:00.0", "10de:1db1", raw_4f, target_pl_w=380)

        # 380W allowed with allow_high_power=True
        patched_380, info_380 = patch_native_prom(
            "0000:c6:00.0", "10de:1db1", raw_4f, target_pl_w=380, allow_high_power=True
        )
        self.assertEqual(info_380["pl_w"], 380)
        self.assertEqual(struct.unpack_from("<II", patched_380, 0x32A8F), (380000, 380000))

        # >380W (e.g. 381W / 450W) MUST ALWAYS be rejected to protect carrier PCBs/VRMs
        for bad_pl in (381, 400, 450):
            with self.assertRaises(ValueError):
                patch_native_prom(
                    "0000:c6:00.0", "10de:1db1", raw_4f, target_pl_w=bad_pl, allow_high_power=True, allow_extreme=True
                )

        # PCIe 7E: HARD-LOCKED at 250W (single 8-pin connector protection) even with allow_high_power!
        raw_7e = make_synthetic_prom("88.00.7E.00.03")
        for bad_pcie_pl in (251, 275, 300):
            with self.assertRaises(ValueError):
                patch_native_prom(
                    "0000:c1:00.0", "10de:1db6", raw_7e, target_pl_w=bad_pcie_pl, allow_high_power=True, allow_extreme=True
                )

        # SXM2 13: MUST refuse >300W even with allow_high_power due to RM WAR
        raw_13 = make_synthetic_prom("88.00.13.00.02", cl=22_386_146)
        meta13 = parse_vbios_metadata(raw_13)
        self.assertTrue(meta13["rm_pl_300w_war"])
        with self.assertRaises(ValueError):
            patch_native_prom("0000:c5:00.0", "10de:1db1", raw_13, target_pl_w=350, allow_high_power=True)

    def test_vfe_safety_invariants_and_ladp20_removed(self):
        raw_4f = make_synthetic_prom("88.00.4F.00.09")
        # Refused without allow_extreme
        with self.assertRaises(ValueError):
            patch_native_prom("0000:c6:00.0", "10de:1db1", raw_4f, clock_mhz=2100)
        with self.assertRaises(ValueError):
            patch_native_prom("0000:c6:00.0", "10de:1db1", raw_4f, vfe_preset="mild")

        # Removed unsafe ladp20 preset MUST be rejected even with allow_extreme=True
        with self.assertRaises(ValueError):
            patch_native_prom("0000:c6:00.0", "10de:1db1", raw_4f, vfe_preset="ladp20", allow_extreme=True)

        # Conservative 'mild' (1.100V) & 'high' (1.125V) MUST preserve factory rail_max, eq2, and thermal derating slope!
        stock_rail_max = struct.unpack_from("<f", raw_4f, 0x316E2)[0]
        stock_eq2 = raw_4f[0x317BF : 0x317BF + 12]
        for preset, expected_hi in (("mild", 1_100_000.0), ("high", 1_125_000.0)):
            patched, info = patch_native_prom(
                "0000:c6:00.0",
                "10de:1db1",
                raw_4f,
                clock_mhz=2100,
                target_pl_w=350,
                vfe_preset=preset,
                allow_extreme=True,
            )
            self.assertEqual(info["vfe_preset"], preset)
            eq0_lo, eq0_hi, _c0, eq0_slope = struct.unpack_from("<ffff", patched, 0x3178F)
            self.assertAlmostEqual(eq0_hi, expected_hi, places=1)
            self.assertLessEqual(eq0_hi, 1_125_000.0)
            self.assertAlmostEqual(eq0_slope, STOCK_4F_THERMAL_DERATING_UV_C, places=2)
            # Factory rail_max (1.175V) and eq2 (1.125V ceiling) MUST remain byte-for-byte stock
            self.assertAlmostEqual(struct.unpack_from("<f", patched, 0x316E2)[0], stock_rail_max, places=1)
            self.assertEqual(patched[0x317BF : 0x317BF + 12], stock_eq2)
            for tail in VBIOS_SPECS["88.00.4F.00.09"]["vn_tails"]:
                self.assertEqual(sum(patched[: tail + 1]) & 0xFF, 0)

    def test_rom_magic_and_bit_b_version_verified(self):
        raw_4f = bytearray(make_synthetic_prom("88.00.4F.00.09"))
        # Corrupt PCI ROM signature 0x55AA -> must fail before patching
        bad_sig = bytearray(raw_4f)
        bad_sig[0] = 0x00
        with self.assertRaises(RuntimeError):
            patch_native_prom("0000:c6:00.0", "10de:1db1", bytes(bad_sig))

        # Corrupt binary BIT 'B' version bytes -> must fail before patching
        bad_ver = bytearray(raw_4f)
        bad_ver[0x380] ^= 0xFF
        with self.assertRaises(RuntimeError):
            patch_native_prom("0000:c6:00.0", "10de:1db1", bytes(bad_ver))

    def test_cache_invalidates_on_gpu_swap_fingerprint_or_version(self):
        raw_a = make_synthetic_prom("88.00.4F.00.09", tail_seed=0x11)
        raw_b = make_synthetic_prom("88.00.4F.00.09", tail_seed=0x22)
        patched_a, info_a = patch_native_prom("0000:c6:00.0", "10de:1db1", raw_a, target_pl_w=350)
        meta_b = parse_vbios_metadata(raw_b)

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            mpath = cdir / "manifest.json"
            save_cached_payload(patched_a, info_a, cache_dir=cdir, manifest_path=mpath)

            ep = VbiosPlanEntry(bdf="0000:c6:00.0", pl_w=350)
            hit = load_cached_payload(
                ep,
                "10de:1db1",
                manifest_path=mpath,
                live_fingerprint=info_a["card_fingerprint"],
                live_ver="88.00.4F.00.09",
            )
            self.assertIsNotNone(hit)
            # Swapped card with different InfoROM fingerprint MUST miss cache
            self.assertIsNone(
                load_cached_payload(
                    ep,
                    "10de:1db1",
                    manifest_path=mpath,
                    live_fingerprint=meta_b["card_fingerprint"],
                    live_ver="88.00.4F.00.09",
                )
            )
            # Swapped card with different VBIOS family MUST miss cache
            self.assertIsNone(
                load_cached_payload(
                    ep,
                    "10de:1db1",
                    manifest_path=mpath,
                    live_fingerprint=info_a["card_fingerprint"],
                    live_ver="88.00.13.00.02",
                )
            )

    def test_read_vbios_conf_no_silent_risk_bypass(self):
        devs = {
            "0000:c5:00.0": {"pci_id": "10de:1db1"},
            "0000:c6:00.0": {"pci_id": "10de:1db1"},
            "0000:c1:00.0": {"pci_id": "10de:1db6"},
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "vbios.conf"
            # Without explicit I_UNDERSTAND_RISK=YES, risk flags MUST stay False!
            p.write_text("ALL_V100 300\n0000:c6:00.0 380 clock=2100 vfe=mild\n", encoding="utf-8")
            plan_no_ack = read_vbios_conf(p, devs)
            self.assertFalse(plan_no_ack["0000:c6:00.0"].allow_extreme)
            self.assertFalse(plan_no_ack["0000:c6:00.0"].allow_high_power)

            # With explicit I_UNDERSTAND_RISK=YES + ALLOW_HIGH_POWER=YES, flags activate
            p.write_text(
                "I_UNDERSTAND_RISK=YES\nALLOW_HIGH_POWER=YES\n0000:c6:00.0 380 clock=2100 vfe=mild\n",
                encoding="utf-8",
            )
            plan_ack = read_vbios_conf(p, devs)
            self.assertTrue(plan_ack["0000:c6:00.0"].allow_extreme)
            self.assertTrue(plan_ack["0000:c6:00.0"].allow_high_power)


if __name__ == "__main__":
    unittest.main()
