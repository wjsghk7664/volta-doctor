import unittest

from volta_doctor.cli import build_parser, main
from volta_doctor.installer import render_units


class TestCliAndInstaller(unittest.TestCase):
    def test_parser_subcommands_and_removed_unsafe_flags(self):
        ap = build_parser()
        a1 = ap.parse_args(["check", "--json", "--redact"])
        self.assertEqual(a1.cmd, "check")
        self.assertTrue(a1.json and a1.redact)

        a2 = ap.parse_args(["probe", "cliff", "--card", "0000:c6:00.0", "--guard-band", "4", "--write-conf"])
        self.assertEqual(a2.probe_mode, "cliff")
        self.assertEqual(a2.guard_band, 4)

        a3 = ap.parse_args(
            [
                "apply",
                "vbios",
                "--pl",
                "380",
                "--clock",
                "2100",
                "--vfe",
                "high",
                "--allow-high-power",
                "--i-understand-risk",
                "--dry-run",
            ]
        )
        self.assertEqual(a3.pl, 380)
        self.assertEqual(a3.vfe, "high")
        self.assertTrue(a3.dry_run)

        # Unsafe ladp20 preset MUST be rejected at CLI parser level
        with self.assertRaises(SystemExit):
            ap.parse_args(["apply", "vbios", "--vfe", "ladp20"])

        # Removed --force-live flag on `apply hbm` MUST be rejected (prevents live upward HBM OC)
        with self.assertRaises(SystemExit):
            ap.parse_args(["apply", "hbm", "--card", "0000:c6:00.0", "--ndiv", "78", "--force-live"])

    def test_install_no_guard_requires_risk_ack_and_validates_temps(self):
        # Installing unlocks with --no-guard without --i-understand-risk MUST fail
        rc_blocked = main(["install", "--no-guard", "--dry-run"])
        self.assertEqual(rc_blocked, 2)

        # With explicit --i-understand-risk --dry-run -> succeeds
        rc_ok = main(["install", "--no-guard", "--i-understand-risk", "--dry-run"])
        self.assertEqual(rc_ok, 0)

        # Unsafe guard thermal ceiling (--hard-temp 85) MUST fail
        rc_bad_temp = main(["install", "--hard-temp", "85", "--dry-run"])
        self.assertEqual(rc_bad_temp, 1)

        # Cliff probe > hard ceiling NDIV 84 MUST fail even with --i-understand-risk
        rc_bad_ndiv = main(["probe", "cliff", "--card", "0000:c6:00.0", "--max-ndiv", "85", "--i-understand-risk"])
        self.assertEqual(rc_bad_ndiv, 2)

    def test_systemd_unit_rendering(self):
        units = render_units("/usr/local/bin/volta-doctor", sbe_trip=1, sbe_action="stepdown")
        self.assertIn("volta-doctor-vbios.service", units)
        self.assertIn("volta-doctor-hbm.service", units)
        self.assertIn("volta-doctor-guard.service", units)
        self.assertIn("--sbe-trip 1 --sbe-action stepdown", units["volta-doctor-guard.service"])
        self.assertIn("Before=nvidia-persistenced.service", units["volta-doctor-vbios.service"])


if __name__ == "__main__":
    unittest.main()
