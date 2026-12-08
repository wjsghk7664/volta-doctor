import unittest

from volta_doctor.guard import GuardConfig, GuardEngine


def _gpu(
    temp=40,
    temp_hbm=-1,
    pl=300.0,
    pmax=350.0,
    sbe=0,
    dbe=0,
    bdf="0000:c6:00.0",
    name="Tesla V100-SXM2-16GB",
):
    return {
        "index": 0,
        "bdf": bdf,
        "name": name,
        "temp_gpu_c": temp,
        "temp_hbm_c": temp_hbm,
        "power_draw_w": 150.0,
        "power_limit_w": pl,
        "power_min_w": 150.0,
        "power_max_w": pmax,
        "vol_sbe": sbe,
        "vol_dbe": dbe,
    }


class TestGuardStateMachine(unittest.TestCase):
    def _make_engine(self, *, hbm_ndiv=80, hbm_mhz=1080.0, fail_ndiv=False, **kwargs):
        calls = {"pl": [], "ndiv": []}

        def set_pl(bdf, w, mn, mx, dry):
            calls["pl"].append((bdf, w))
            return w

        def set_ndiv(bdf, ndiv, dry):
            calls["ndiv"].append((bdf, ndiv))
            if fail_ndiv:
                raise RuntimeError("simulated BAR0 failure")
            return 13.5 * ndiv

        eng = GuardEngine(GuardConfig(**kwargs), set_pl_fn=set_pl, set_ndiv_fn=set_ndiv, log_fn=lambda _m: None)
        eng.update_clocks({"0000:c6:00.0": hbm_ndiv}, {"0000:c6:00.0": hbm_mhz})
        return eng, calls

    def test_guard_config_validation(self):
        with self.assertRaises(ValueError):
            GuardConfig(hard_temp_c=85, emerg_temp_c=90)
        with self.assertRaises(ValueError):
            GuardConfig(soft_temp_c=72, hard_temp_c=70)
        with self.assertRaises(ValueError):
            GuardConfig(sbe_delta_trip=0)
        with self.assertRaises(ValueError):
            GuardConfig(soft_watts=50.0)

    def test_zero_sbe_restore_mode_uses_bdf(self):
        eng, calls = self._make_engine(sbe_delta_trip=1, sbe_action="restore")
        self.assertEqual(eng.step([_gpu(sbe=0)]), [])
        acts = eng.step([_gpu(sbe=1)])
        self.assertEqual(acts, ["0000:c6:00.0:HARD_ECC_TRIP"])
        self.assertEqual(calls["ndiv"][-1], ("0000:c6:00.0", 65))
        # Power limit callback MUST receive immutable PCI BDF string, never volatile integer index!
        self.assertEqual(calls["pl"][-1][0], "0000:c6:00.0")
        self.assertEqual(eng.cards["0000:c6:00.0"]["state"], "TRIPPED_ECC")

    def test_sbe_stepdown_then_hard_restore(self):
        eng, calls = self._make_engine(sbe_delta_trip=1, sbe_action="stepdown", sbe_stepdown_ndiv=2)
        eng.step([_gpu(sbe=0)])
        acts1 = eng.step([_gpu(sbe=1)])
        self.assertEqual(acts1, ["0000:c6:00.0:SBE_STEPDOWN:78"])
        self.assertEqual(calls["ndiv"][-1], ("0000:c6:00.0", 78))
        self.assertEqual(eng.cards["0000:c6:00.0"]["state"], "OK")
        acts2 = eng.step([_gpu(sbe=2)])
        self.assertEqual(acts2, ["0000:c6:00.0:HARD_ECC_TRIP"])
        self.assertEqual(calls["ndiv"][-1], ("0000:c6:00.0", 65))
        self.assertEqual(eng.cards["0000:c6:00.0"]["state"], "TRIPPED_ECC")

    def test_hbm_memory_temp_trips_guard_even_when_gpu_die_cool(self):
        eng, calls = self._make_engine(hard_temp_c=70, hard_hits=2)
        # GPU die is cool (58C), but HBM2 junction is hot (71C)!
        eng.step([_gpu(temp=58, temp_hbm=71)])
        acts = eng.step([_gpu(temp=58, temp_hbm=71)])
        self.assertEqual(acts, ["0000:c6:00.0:HARD_THERMAL_TRIP"])
        self.assertEqual(calls["ndiv"][-1], ("0000:c6:00.0", 65))

    def test_power_unlocked_card_protected_at_stock_hbm_clock(self):
        # Card runs stock 877.5 MHz HBM2, but Soft-vBIOS unlocked power_max_w = 350 W (> 300 W stock SXM2)
        eng, calls = self._make_engine(
            hbm_ndiv=65,
            hbm_mhz=877.5,
            soft_hits=2,
            hard_hits=2,
            power_unlock_soft_temp_c=72,
            power_unlock_hard_temp_c=76,
        )
        # Soft power throttle at 72C x 2 -> drops 350W back to stock 300W SXM2
        eng.step([_gpu(temp=73, pl=350.0, pmax=350.0)])
        acts1 = eng.step([_gpu(temp=73, pl=350.0, pmax=350.0)])
        self.assertEqual(acts1, ["0000:c6:00.0:POWER_SOFT_THROTTLE"])
        self.assertEqual(calls["pl"][-1], ("0000:c6:00.0", 300.0))
        self.assertEqual(calls["ndiv"], [])

        # Hard power thermal cut at 76C -> cuts PL immediately to 180W (soft_watts) and latches TRIPPED_TEMP
        acts2 = eng.step([_gpu(temp=77, pl=300.0, pmax=350.0)])
        self.assertEqual(acts2, ["0000:c6:00.0:POWER_THERMAL_CUT"])
        self.assertEqual(eng.cards["0000:c6:00.0"]["state"], "TRIPPED_TEMP")
        self.assertEqual(calls["pl"][-1], ("0000:c6:00.0", 180.0))

    def test_resilience_when_set_ndiv_raises(self):
        # Even if BAR0 PLL restore fails, daemon MUST NOT crash and MUST still lower power limit!
        eng, calls = self._make_engine(sbe_delta_trip=1, sbe_action="restore", fail_ndiv=True)
        eng.step([_gpu(sbe=0)])
        acts = eng.step([_gpu(sbe=1)])
        self.assertEqual(acts, ["0000:c6:00.0:HARD_ECC_TRIP"])
        self.assertEqual(calls["pl"][-1], ("0000:c6:00.0", 160.0))

    def test_baseline_pl_recovers_after_restart_while_throttled(self):
        eng, _calls = self._make_engine(soft_watts=180.0, hard_watts=160.0)
        # Daemon restarts while card was already soft-throttled to 180W (pmax=350W)
        eng.step([_gpu(temp=45, pl=180.0, pmax=350.0)])
        self.assertEqual(eng.cards["0000:c6:00.0"]["baseline_pl"], 350.0)

    def test_soft_and_hard_thermal_lifecycle(self):
        eng, calls = self._make_engine(
            soft_temp_c=67,
            soft_hits=2,
            soft_clear_c=58,
            soft_clear_hits=2,
            hard_temp_c=70,
            hard_hits=2,
            hard_pl_clear_c=55,
            hard_pl_clear_hits=2,
        )
        eng.step([_gpu(temp=68)])
        self.assertEqual(eng.cards["0000:c6:00.0"]["state"], "OK")
        self.assertEqual(eng.step([_gpu(temp=68)]), ["0000:c6:00.0:SOFT_THROTTLE"])
        self.assertEqual(eng.cards["0000:c6:00.0"]["state"], "SOFT_THROTTLE")

        eng.step([_gpu(temp=56)])
        self.assertEqual(eng.step([_gpu(temp=56)]), ["0000:c6:00.0:SOFT_CLEAR"])
        self.assertEqual(eng.cards["0000:c6:00.0"]["state"], "OK")

        eng.step([_gpu(temp=71)])
        self.assertEqual(eng.step([_gpu(temp=71)]), ["0000:c6:00.0:HARD_THERMAL_TRIP"])
        self.assertEqual(eng.cards["0000:c6:00.0"]["state"], "TRIPPED_TEMP")
        self.assertEqual(calls["ndiv"][-1], ("0000:c6:00.0", 65))

        eng.step([_gpu(temp=50)])
        self.assertEqual(eng.step([_gpu(temp=50)]), ["0000:c6:00.0:THERMAL_PL_RESTORE"])
        self.assertEqual(eng.cards["0000:c6:00.0"]["state"], "TRIPPED_TEMP")


if __name__ == "__main__":
    unittest.main()
