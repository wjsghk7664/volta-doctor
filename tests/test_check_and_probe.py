import unittest
from unittest import mock

from volta_doctor.check import (
    detect_cooling_skew,
    grade_hbm_health,
    parse_dmesg_aer_and_xids,
)
from volta_doctor.probe import _preflight_probe_gpu, compute_recommended_ndiv, run_hbm_soak


class TestCheckAndProbeLogic(unittest.TestCase):
    def test_dmesg_aer_and_xid_parser(self):
        sample = """
[Wed Dec  9 07:48:14 2026] pcieport 0000:c0:01.1: AER: Correctable error message received from 0000:c3:00.0
[Wed Dec  9 07:48:15 2026] pcieport 0000:c0:01.1: AER: Correctable error message received from 0000:c3:00.0
[Wed Dec  9 07:49:00 2026] NVRM: Xid (PCI:0000:c4:00): 48, An uncorrectable double bit error (DBE)
[Wed Dec  9 07:49:01 2026] pcieport 0000:c0:01.1: AER: Uncorrectable error message received from 0000:c4:00.0
"""
        parsed = parse_dmesg_aer_and_xids(sample)
        self.assertEqual(parsed["0000:c3:00.0"]["aer_corr"], 2)
        self.assertEqual(parsed["0000:c4:00.0"]["xid"], 1)
        self.assertEqual(parsed["0000:c4:00.0"]["aer_uncorr"], 1)

    def test_cooling_skew_detection(self):
        gpus = [
            {"bdf": "0000:c5:00.0", "name": "Tesla V100-SXM2-16GB", "temp_gpu_c": 52},
            {"bdf": "0000:c6:00.0", "name": "Tesla V100-SXM2-16GB", "temp_gpu_c": 34},
            {"bdf": "0000:c7:00.0", "name": "Tesla V100-SXM2-16GB", "temp_gpu_c": 35},
        ]
        warns = detect_cooling_skew(gpus, skew_threshold_c=10)
        self.assertEqual(len(warns), 1)
        self.assertEqual(warns[0]["bdf"], "0000:c5:00.0")
        self.assertEqual(warns[0]["delta_c"], 18)

    def test_hbm_health_grading(self):
        self.assertEqual(
            grade_hbm_health({"vol_dbe": 0, "vol_sbe": 0, "ret_sbe": 0, "ret_dbe": 0, "ret_pending": "No"})["grade"],
            "A",
        )
        self.assertEqual(
            grade_hbm_health({"vol_dbe": 0, "vol_sbe": 0, "ret_sbe": 3, "ret_dbe": 0, "ret_pending": "No"})["grade"],
            "B",
        )
        self.assertEqual(
            grade_hbm_health({"vol_dbe": 0, "vol_sbe": 1, "ret_sbe": 0, "ret_dbe": 0, "ret_pending": "No"})["grade"],
            "C",
        )
        self.assertEqual(
            grade_hbm_health({"vol_dbe": 1, "vol_sbe": 0, "ret_sbe": 0, "ret_dbe": 0, "ret_pending": "No"})["grade"],
            "D",
        )

    def test_guard_band_recommendation(self):
        rec, _ = compute_recommended_ndiv(80, 82, ret_sbe=0, ret_dbe=0, guard_band=3)
        self.assertEqual(rec, 79)
        rec2, _ = compute_recommended_ndiv(80, 82, ret_sbe=2, ret_dbe=0, guard_band=3)
        self.assertEqual(rec2, 78)
        rec3, _ = compute_recommended_ndiv(82, None, ret_sbe=0, ret_dbe=0, guard_band=3)
        self.assertEqual(rec3, 80)

    def test_probe_preflight_hardware_safety_guards(self):
        base_gpu = {
            "bdf": "0000:c6:00.0",
            "name": "Tesla V100-SXM2-16GB",
            "vol_dbe": 0,
            "ret_pending": "No",
            "temp_gpu_c": 42,
            "temp_hbm_c": 45,
            "mem_total_mib": 16384,
            "power_draw_w": 55.0,
        }
        # Non-V100 GPU refused
        with mock.patch("volta_doctor.probe._get_gpu_snap", return_value={**base_gpu, "name": "NVIDIA A100-SXM4-80GB"}):
            with self.assertRaises(RuntimeError):
                _preflight_probe_gpu("0000:c6:00.0")

        # Active DBE refused
        with mock.patch("volta_doctor.probe._get_gpu_snap", return_value={**base_gpu, "vol_dbe": 1}):
            with self.assertRaises(RuntimeError):
                _preflight_probe_gpu("0000:c6:00.0")

        # Unsafe max_temp_c > 80C refused
        with mock.patch("volta_doctor.probe._get_gpu_snap", return_value=base_gpu):
            with self.assertRaises(ValueError):
                _preflight_probe_gpu("0000:c6:00.0", max_temp_c=85)

        # Already hot HBM temp refused before allocation
        with mock.patch("volta_doctor.probe._get_gpu_snap", return_value={**base_gpu, "temp_hbm_c": 69}):
            with self.assertRaises(RuntimeError):
                _preflight_probe_gpu("0000:c6:00.0", max_temp_c=68)

        # Active compute app refused when require_idle=True
        with (
            mock.patch("volta_doctor.probe._get_gpu_snap", return_value=base_gpu),
            mock.patch("volta_doctor.probe.query_compute_apps", return_value=[{"bdf": "0000:c6:00.0", "pid": 4321}]),
        ):
            with self.assertRaises(RuntimeError):
                _preflight_probe_gpu("0000:c6:00.0", require_idle=True)

        # VRAM bounds validation in run_hbm_soak (tiny & oversized gib rejected before CUDA init)
        with (
            mock.patch("volta_doctor.probe._get_gpu_snap", return_value=base_gpu),
            mock.patch("volta_doctor.probe.query_compute_apps", return_value=[]),
            mock.patch("volta_doctor.probe.count_dmesg_xids", return_value=0),
        ):
            with self.assertRaises(ValueError):
                run_hbm_soak("0000:c6:00.0", duration_sec=5.0, gib=0.1)
            with self.assertRaises(ValueError):
                run_hbm_soak("0000:c6:00.0", duration_sec=5.0, gib=15.5)


if __name__ == "__main__":
    unittest.main()
