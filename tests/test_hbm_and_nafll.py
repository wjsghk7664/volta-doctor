import mmap
import struct
import tempfile
import unittest
from pathlib import Path

from volta_doctor.constants import BAR0_LEN, BOOT0_GV100, FORBIDDEN_READ_START, HBMPLL_COEFF_MC
from volta_doctor.hbm import ndiv_to_mhz, parse_hbm_conf, set_hbm_ndiv, write_hbm_conf
from volta_doctor.nafll import canonical_domain, set_nafll_dividers
from volta_doctor.utils import GuardedBar0, norm_bdf


class TestHbmAndNafllSafety(unittest.TestCase):
    def test_bdf_normalization(self):
        self.assertEqual(norm_bdf("00000000:C6:00.0"), "0000:c6:00.0")
        self.assertEqual(norm_bdf("c6:00.0"), "0000:c6:00.0")
        self.assertEqual(norm_bdf("0000:41:00.0"), "0000:41:00.0")

    def test_guarded_bar0_forbidden_window_and_canary(self):
        mm = mmap.mmap(-1, BAR0_LEN)
        try:
            struct.pack_into("<I", mm, 0, BOOT0_GV100)
            bar0 = GuardedBar0("0000:c6:00.0", mm, writable=False)
            bar0.canary("ok")
            with self.assertRaises(RuntimeError):
                bar0.rd_raw(HBMPLL_COEFF_MC)
            with self.assertRaises(RuntimeError):
                bar0.rd_raw(FORBIDDEN_READ_START)
            with self.assertRaises(RuntimeError):
                bar0.wr(0x100, 0x1234)

            # Corrupt canary -> immediate failure
            struct.pack_into("<I", mm, 0, 0xBAD00100)
            with self.assertRaises(RuntimeError):
                bar0.canary("poisoned")
        finally:
            mm.close()

    def test_ndiv_bounds_and_conf_roundtrip(self):
        self.assertEqual(ndiv_to_mhz(65), 877.5)
        self.assertEqual(ndiv_to_mhz(78), 1053.0)
        self.assertEqual(ndiv_to_mhz(82), 1107.0)
        with self.assertRaises(ValueError):
            set_hbm_ndiv("0000:c6:00.0", 64, dry_run=True)
        with self.assertRaises(ValueError):
            set_hbm_ndiv("0000:c6:00.0", 83, dry_run=True, allow_experimental=False)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "hbm.conf"
            write_hbm_conf(p, {"0000:c6:00.0": 78, "0000:c8:00.0": 80})
            loaded = parse_hbm_conf(p)
            self.assertEqual(loaded, {"0000:c6:00.0": 78, "0000:c8:00.0": 80})

    def test_nafll_experimental_gate_and_aliases(self):
        self.assertEqual(canonical_domain("gpc"), "sm")
        self.assertEqual(canonical_domain("sys"), "xbarE")
        self.assertEqual(canonical_domain("nvd"), "video")
        with self.assertRaises(ValueError):
            set_nafll_dividers("0000:c1:00.0", {"sm": 26}, dry_run=True, allow_experimental=False)
        with self.assertRaises(ValueError):
            set_nafll_dividers("0000:c1:00.0", {"sm": 19}, dry_run=True, allow_experimental=True)


if __name__ == "__main__":
    unittest.main()
