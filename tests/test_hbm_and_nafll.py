import mmap
import struct
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from volta_doctor.constants import (
    BAR0_LEN,
    BOOT0_GV100,
    FBPA_CFG_BASE,
    FBPA_COEFF_BASE,
    FBPA_COUNT,
    FBPA_STRIDE,
    FORBIDDEN_READ_START,
    HBMPLL_COEFF_MC,
    NAFLL_DOMAINS,
    NAFLL_EXPECTED_UPPER16,
)
from volta_doctor.hbm import ndiv_to_mhz, parse_hbm_conf, set_hbm_ndiv, write_hbm_conf
from volta_doctor.nafll import canonical_domain, set_nafll_dividers
from volta_doctor.utils import GuardedBar0, norm_bdf


class TestHbmAndNafllSafety(unittest.TestCase):
    def test_bdf_normalization(self):
        self.assertEqual(norm_bdf("00000000:C6:00.0"), "0000:c6:00.0")
        self.assertEqual(norm_bdf("c6:00.0"), "0000:c6:00.0")
        self.assertEqual(norm_bdf("0000:41:00.0"), "0000:41:00.0")

    def test_guarded_bar0_whitelist_forbidden_window_and_canary(self):
        mm = mmap.mmap(-1, BAR0_LEN)
        try:
            struct.pack_into("<I", mm, 0, BOOT0_GV100)
            bar0_ro = GuardedBar0("0000:c6:00.0", mm, writable=False)
            bar0_ro.canary("ok")
            with self.assertRaises(RuntimeError):
                bar0_ro.rd_raw(HBMPLL_COEFF_MC)
            with self.assertRaises(RuntimeError):
                bar0_ro.rd_raw(FORBIDDEN_READ_START)
            with self.assertRaises(RuntimeError):
                bar0_ro.wr(HBMPLL_COEFF_MC, 0x00014E02)

            # Even when writable=True, ANY non-whitelisted BAR0 offset (SPI flash, VRM PWM, fuse, etc.) MUST fail!
            bar0_rw = GuardedBar0("0000:c6:00.0", mm, writable=True)
            for forbidden_wr_off in (0x000000, 0x000100, 0x001400, 0x020340, 0x021040, 0x300000):
                with self.assertRaises(RuntimeError):
                    bar0_rw.wr(forbidden_wr_off, 0xDEADBEEF)

            # Whitelisted HBMPLL & NAFLL offsets succeed when writable=True
            bar0_rw.wr(HBMPLL_COEFF_MC, 0x00014102)
            bar0_rw.wr(NAFLL_DOMAINS["xbar0"][0], (NAFLL_EXPECTED_UPPER16 << 16) | 27)

            # Corrupt canary -> immediate failure
            struct.pack_into("<I", mm, 0, 0xBAD00100)
            with self.assertRaises(RuntimeError):
                bar0_rw.canary("poisoned")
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
        # Hard experimental cap is 84 (1134 MHz); 85 MUST always be rejected
        with self.assertRaises(ValueError):
            set_hbm_ndiv("0000:c6:00.0", 85, dry_run=True, allow_experimental=True)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "hbm.conf"
            write_hbm_conf(p, {"0000:c6:00.0": 78, "0000:c8:00.0": 80})
            loaded = parse_hbm_conf(p)
            self.assertEqual(loaded, {"0000:c6:00.0": 78, "0000:c8:00.0": 80})

    def test_hbm_force_live_refuses_upward_overclock_under_load(self):
        mm = mmap.mmap(-1, BAR0_LEN)
        try:
            struct.pack_into("<I", mm, 0, BOOT0_GV100)
            # Current NDIV = 65 (stock 877.5 MHz), mdiv=2, pldiv=1 -> coeff = 0x00014102
            for i in range(FBPA_COUNT):
                struct.pack_into("<I", mm, FBPA_COEFF_BASE + i * FBPA_STRIDE, 0x00014102)
                struct.pack_into("<I", mm, FBPA_CFG_BASE + i * FBPA_STRIDE, 0x20)

            @contextmanager
            def fake_open_bar0(bdf, writable=False):
                yield GuardedBar0(bdf, mm, writable=writable)

            busy_gpu = {
                "bdf": "0000:c6:00.0",
                "name": "Tesla V100-SXM2-16GB",
                "vol_dbe": 0,
                "ret_pending": "No",
                "mem_used_mib": 4096,
                "util_gpu_pct": 85,
            }
            with (
                mock.patch("volta_doctor.hbm.require_root"),
                mock.patch("volta_doctor.hbm.discover_v100_pci", return_value={"0000:c6:00.0": {"pci_id": "10de:1db1"}}),
                mock.patch("volta_doctor.hbm.query_nvidia_smi", return_value=[busy_gpu]),
                mock.patch("volta_doctor.hbm.query_compute_apps", return_value=[{"bdf": "0000:c6:00.0", "pid": 9999}]),
                mock.patch("volta_doctor.hbm.open_bar0", side_effect=fake_open_bar0),
            ):
                # Even with force_live=True, UPWARD switch (65 -> 78) on busy GPU MUST be refused!
                with self.assertRaises(RuntimeError):
                    set_hbm_ndiv("0000:c6:00.0", 78, dry_run=False, wait_idle_sec=0.0, force_live=True)
        finally:
            mm.close()

    def test_nafll_experimental_gate_sm_floor_and_header_assert(self):
        self.assertEqual(canonical_domain("gpc"), "sm")
        self.assertEqual(canonical_domain("sys"), "xbarE")
        self.assertEqual(canonical_domain("nvd"), "video")
        # Experimental gate required for M < 27
        with self.assertRaises(ValueError):
            set_nafll_dividers("0000:c1:00.0", {"sm": 26}, dry_run=True, allow_experimental=False)
        # SM hard floor is M >= 25 (24 must fail even with allow_experimental=True)
        with self.assertRaises(ValueError):
            set_nafll_dividers("0000:c1:00.0", {"sm": 24}, dry_run=True, allow_experimental=True)
        # Non-SM hard floor is M >= 23 (22 must fail)
        with self.assertRaises(ValueError):
            set_nafll_dividers("0000:c1:00.0", {"xbar0": 22}, dry_run=True, allow_experimental=True)

        # Unexpected NAFLL upper 16-bit header (!= 0xB901) MUST abort before writing!
        mm = mmap.mmap(-1, BAR0_LEN)
        try:
            struct.pack_into("<I", mm, 0, BOOT0_GV100)
            struct.pack_into("<I", mm, NAFLL_DOMAINS["xbar0"][0], 0x1234001B)  # bad upper 16 bits!

            @contextmanager
            def fake_open_bar0(bdf, writable=False):
                yield GuardedBar0(bdf, mm, writable=writable)

            with (
                mock.patch("volta_doctor.nafll.require_root"),
                mock.patch("volta_doctor.nafll.discover_v100_pci", return_value={"0000:c1:00.0": {"pci_id": "10de:1db6"}}),
                mock.patch("volta_doctor.nafll.query_compute_apps", return_value=[]),
                mock.patch("volta_doctor.nafll.open_bar0", side_effect=fake_open_bar0),
            ):
                with self.assertRaises(RuntimeError):
                    set_nafll_dividers("0000:c1:00.0", {"xbar0": 25}, dry_run=False, allow_experimental=True)
        finally:
            mm.close()


if __name__ == "__main__":
    unittest.main()
