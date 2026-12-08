import unittest

from volta_doctor.guard import GuardConfig, GuardEngine


def _gpu(temp=40, pl=300.0, sbe=0, dbe=0, bdf="0000:c6:00.0"):
    return {
        "index": 0,
        "bdf": bdf,
        "name": "Tesla V100-SXM2-16GB",
        "temp_gpu_c": temp,
        "power_draw_w": 150.0,
        "power_limit_w": pl,
        "power_min_w": 150.0,
        "power_max_w": 350.0,
        "vol_sbe": sbe,
        "vol_dbe": dbe,
    }


class TestGuardStateMachine(unittest.TestCase):
    def _make_engine(self, **kwargs):
        calls = {"pl": [], "ndiv": []}

        def set_pl(idx, w, mn, mx, dry):
            calls["pl"].append((idx, w))
            return w

        def set_ndiv(bdf, ndiv, dry):
            calls["ndiv"].append((bdf, ndiv))
            return 13.5 * ndiv

        eng = GuardEngine(GuardConfig(**kwargs), set_pl_fn=set_pl, set_ndiv_fn=set_ndiv, log_fn=lambda _m: None)
        eng.update_clocks({"0000:c6:00.0": 80}, {"0000:c6:00.0": 1080.0})
        return eng, calls

    def test_zero_sbe_restore_mode(self):
        eng, calls = self._make_engine(sbe_delta_trip=1, sbe_action="restore")
        self.assertEqual(eng.step([_gpu(sbe=0)]), [])
        acts = eng.step([_gpu(sbe=1)])
        self.assertEqual(acts, ["0000:c6:00.0:HARD_ECC_TRIP"])
        self.assertEqual(calls["ndiv"][-1], ("0000:c6:00.0", 65))
        self.assertEqual(eng.cards["0000:c6:00.0"]["state"], "TRIPPED_ECC")

    def test_sbe_stepdown_then_hard_restore(self):
        eng, calls = self._make_engine(sbe_delta_trip=1, sbe_action="stepdown", sbe_stepdown_ndiv=2)
        eng.step([_gpu(sbe=0)])
        # First SBE -> step down NDIV 80 -> 78
        acts1 = eng.step([_gpu(sbe=1)])
        self.assertEqual(acts1, ["0000:c6:00.0:SBE_STEPDOWN:78"])
        self.assertEqual(calls["ndiv"][-1], ("0000:c6:00.0", 78))
        self.assertEqual(eng.cards["0000:c6:00.0"]["state"], "OK")
        # Second SBE -> hard ECC trip & stock restore 65
        acts2 = eng.step([_gpu(sbe=2)])
        self.assertEqual(acts2, ["0000:c6:00.0:HARD_ECC_TRIP"])
        self.assertEqual(calls["ndiv"][-1], ("0000:c6:00.0", 65))
        self.assertEqual(eng.cards["0000:c6:00.0"]["state"], "TRIPPED_ECC")

    def test_soft_and_hard_thermal_lifecycle(self):
        eng, calls = self._make_engine(soft_temp_c=67, soft_hits=2, soft_clear_c=58, soft_clear_hits=2, hard_temp_c=70, hard_hits=2, hard_pl_clear_c=55, hard_pl_clear_hits=2)
        eng.step([_gpu(temp=68)])
        self.assertEqual(eng.cards["0000:c6:00.0"]["state"], "OK")
        self.assertEqual(eng.step([_gpu(temp=68)]), ["0000:c6:00.0:SOFT_THROTTLE"])
        self.assertEqual(eng.cards["0000:c6:00.0"]["state"], "SOFT_THROTTLE")

        # Cool down clears soft throttle
        eng.step([_gpu(temp=56)])
        self.assertEqual(eng.step([_gpu(temp=56)]), ["0000:c6:00.0:SOFT_CLEAR"])
        self.assertEqual(eng.cards["0000:c6:00.0"]["state"], "OK")

        # Hard thermal trip
        eng.step([_gpu(temp=71)])
        self.assertEqual(eng.step([_gpu(temp=71)]), ["0000:c6:00.0:HARD_THERMAL_TRIP"])
        self.assertEqual(eng.cards["0000:c6:00.0"]["state"], "TRIPPED_TEMP")
        self.assertEqual(calls["ndiv"][-1], ("0000:c6:00.0", 65))

        # Cooldown restores PL while keeping stock HBM
        eng.step([_gpu(temp=50)])
        self.assertEqual(eng.step([_gpu(temp=50)]), ["0000:c6:00.0:THERMAL_PL_RESTORE"])
        self.assertEqual(eng.cards["0000:c6:00.0"]["state"], "TRIPPED_TEMP")


if __name__ == "__main__":
    unittest.main()
