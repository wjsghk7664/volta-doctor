import struct
import tempfile
import unittest
from pathlib import Path

from volta_doctor.constants import PROM_READ_LEN, VBIOS_SPECS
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

    # Minimal BIT table with 'i' token
    buf[0x1B0:0x1B6] = b"\xFF\xB8BIT\x00"
    buf[0x1B8] = 12  # hdr_sz
    buf[0x1B9] = 6   # tok_sz
    buf[0x1BA] = 1   # tok_cnt
    struct.pack_into("<BBHH", buf, 0x1BC, ord("i"), 2, 0x60, 0x3A0)
    struct.pack_into("<I", buf, 0x3A0 + 0x07, cl)
    buf[0x3A0 + 0x0F : 0x3A0 + 0x17] = b"03/26/18"
    buf[0x3A0 + 0x34 : 0x3A0 + 0x3C] = project.encode("ascii")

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
            # Check static clock ceiling upgraded to 1912 / 478 while preserving 0x8000 flag
            base = spec["clock_base"]
            self.assertEqual(struct.unpack_from("<H", patched, base + 0x23)[0], 478)
            for rel in (0x6E, 0x97, 0xC0, 0xE9):
                w, q = struct.unpack_from("<HH", patched, base + rel)
                self.assertEqual(w & 0x7FFF, 1912)
                self.assertEqual(q, 478)

    def test_power_limit_safe_and_rm_war_clamp(self):
        raw_4f = make_synthetic_prom("88.00.4F.00.09")
        patched, info = patch_native_prom("0000:c6:00.0", "10de:1db1", raw_4f, target_pl_w=350)
        self.assertEqual(info["pl_w"], 350)
        self.assertEqual(struct.unpack_from("<II", patched, 0x32A8F), (350000, 350000))

        # >350W rejected without allow_high_power
        with self.assertRaises(ValueError):
            patch_native_prom("0000:c6:00.0", "10de:1db1", raw_4f, target_pl_w=450)
        # Allowed with allow_high_power=True
        patched_450, info_450 = patch_native_prom(
            "0000:c6:00.0", "10de:1db1", raw_4f, target_pl_w=450, allow_high_power=True
        )
        self.assertEqual(info_450["pl_w"], 450)
        self.assertEqual(struct.unpack_from("<II", patched_450, 0x32A8F), (450000, 450000))

        # 88.00.13.00.02 MUST refuse >300W even with allow_high_power due to RM WAR
        raw_13 = make_synthetic_prom("88.00.13.00.02", cl=22_386_146)
        meta13 = parse_vbios_metadata(raw_13)
        self.assertTrue(meta13["rm_pl_300w_war"])
        with self.assertRaises(ValueError):
            patch_native_prom("0000:c5:00.0", "10de:1db1", raw_13, target_pl_w=350, allow_high_power=True)

    def test_extreme_clock_and_vfe_presets_4f(self):
        raw_4f = make_synthetic_prom("88.00.4F.00.09")
        # Refused without allow_extreme
        with self.assertRaises(ValueError):
            patch_native_prom("0000:c6:00.0", "10de:1db1", raw_4f, clock_mhz=2500)
        with self.assertRaises(ValueError):
            patch_native_prom("0000:c6:00.0", "10de:1db1", raw_4f, vfe_preset="ladp20")

        # Full ladp20 extreme unlock
        patched, info = patch_native_prom(
            "0000:c6:00.0",
            "10de:1db1",
            raw_4f,
            clock_mhz=2500,
            target_pl_w=450,
            vfe_preset="ladp20",
            allow_high_power=True,
            allow_extreme=True,
        )
        self.assertEqual(info["clock_mhz"], 2500)
        self.assertEqual(info["vfe_preset"], "ladp20")
        self.assertAlmostEqual(struct.unpack_from("<f", patched, 0x318E7)[0], 2500.0, places=2)
        self.assertAlmostEqual(struct.unpack_from("<f", patched, 0x316E2)[0], 1_282_000.0, places=1)
        self.assertAlmostEqual(struct.unpack_from("<f", patched, 0x317BF)[0], 1_275_500.0, places=1)
        for tlv_off in VBIOS_SPECS["88.00.4F.00.09"]["tlv_offs"]:
            self.assertEqual(struct.unpack_from("<H", patched, tlv_off)[0], 2500)
        for tail in VBIOS_SPECS["88.00.4F.00.09"]["vn_tails"]:
            self.assertEqual(sum(patched[: tail + 1]) & 0xFF, 0)

    def test_cache_invalidates_on_gpu_swap_fingerprint(self):
        raw_a = make_synthetic_prom("88.00.4F.00.09", tail_seed=0x11)
        raw_b = make_synthetic_prom("88.00.4F.00.09", tail_seed=0x22)
        patched_a, info_a = patch_native_prom("0000:c6:00.0", "10de:1db1", raw_a, target_pl_w=350)
        meta_b = parse_vbios_metadata(raw_b)

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            mpath = cdir / "manifest.json"
            save_cached_payload(patched_a, info_a, cache_dir=cdir, manifest_path=mpath)

            ep = VbiosPlanEntry(bdf="0000:c6:00.0", pl_w=350)
            hit = load_cached_payload(ep, "10de:1db1", manifest_path=mpath, live_fingerprint=info_a["card_fingerprint"])
            self.assertIsNotNone(hit)
            # Swapped card with different InfoROM fingerprint MUST miss cache
            miss = load_cached_payload(ep, "10de:1db1", manifest_path=mpath, live_fingerprint=meta_b["card_fingerprint"])
            self.assertIsNone(miss)

    def test_read_vbios_conf(self):
        devs = {
            "0000:c5:00.0": {"pci_id": "10de:1db1"},
            "0000:c6:00.0": {"pci_id": "10de:1db1"},
            "0000:c1:00.0": {"pci_id": "10de:1db6"},
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "vbios.conf"
            p.write_text("ALL_V100 300\n0000:c6:00.0 350 clock=2200 vfe=mild\n", encoding="utf-8")
            plan = read_vbios_conf(p, devs)
            self.assertEqual(plan["0000:c5:00.0"].pl_w, 300)
            self.assertEqual(plan["0000:c6:00.0"].pl_w, 350)
            self.assertEqual(plan["0000:c6:00.0"].clock_mhz, 2200)
            self.assertEqual(plan["0000:c6:00.0"].vfe_preset, "mild")
            self.assertTrue(plan["0000:c6:00.0"].allow_extreme)


if __name__ == "__main__":
    unittest.main()
