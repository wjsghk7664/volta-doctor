import unittest

from volta_doctor.check import (
    detect_cooling_skew,
    grade_hbm_health,
    parse_dmesg_aer_and_xids,
)
from volta_doctor.probe import compute_recommended_ndiv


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
        self.assertEqual(grade_hbm_health({"vol_dbe": 0, "vol_sbe": 0, "ret_sbe": 0, "ret_dbe": 0, "ret_pending": "No"})["grade"], "A")
        self.assertEqual(grade_hbm_health({"vol_dbe": 0, "vol_sbe": 0, "ret_sbe": 3, "ret_dbe": 0, "ret_pending": "No"})["grade"], "B")
        self.assertEqual(grade_hbm_health({"vol_dbe": 0, "vol_sbe": 1, "ret_sbe": 0, "ret_dbe": 0, "ret_pending": "No"})["grade"], "C")
        self.assertEqual(grade_hbm_health({"vol_dbe": 1, "vol_sbe": 0, "ret_sbe": 0, "ret_dbe": 0, "ret_pending": "No"})["grade"], "D")

    def test_guard_band_recommendation(self):
        # Cliff at 82 (1107 MHz), 0 retired -> 82 - 3 = 79 (1066.5 MHz)
        rec, _ = compute_recommended_ndiv(80, 82, ret_sbe=0, ret_dbe=0, guard_band=3)
        self.assertEqual(rec, 79)
        # Cliff at 82 with retired pages -> extra +1 step margin -> 78 (1053 MHz)
        rec2, _ = compute_recommended_ndiv(80, 82, ret_sbe=2, ret_dbe=0, guard_band=3)
        self.assertEqual(rec2, 78)
        # No cliff through 82 -> 2-step 24/7 cushion -> 80 (1080 MHz)
        rec3, _ = compute_recommended_ndiv(82, None, ret_sbe=0, ret_dbe=0, guard_band=3)
        self.assertEqual(rec3, 80)


if __name__ == "__main__":
    unittest.main()
