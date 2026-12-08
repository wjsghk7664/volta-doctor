import unittest

from volta_doctor.cli import build_parser
from volta_doctor.installer import render_units


class TestCliAndInstaller(unittest.TestCase):
    def test_parser_subcommands(self):
        ap = build_parser()
        a1 = ap.parse_args(["check", "--json", "--redact"])
        self.assertEqual(a1.cmd, "check")
        self.assertTrue(a1.json and a1.redact)

        a2 = ap.parse_args(["probe", "cliff", "--card", "0000:c6:00.0", "--guard-band", "4", "--write-conf"])
        self.assertEqual(a2.probe_mode, "cliff")
        self.assertEqual(a2.guard_band, 4)

        a3 = ap.parse_args(["apply", "vbios", "--pl", "350", "--clock", "2500", "--vfe", "ladp20", "--allow-high-power", "--i-understand-risk", "--dry-run"])
        self.assertEqual(a3.pl, 350)
        self.assertEqual(a3.vfe, "ladp20")
        self.assertTrue(a3.dry_run)

    def test_systemd_unit_rendering(self):
        units = render_units("/usr/local/bin/volta-doctor", sbe_trip=1, sbe_action="stepdown")
        self.assertIn("volta-doctor-vbios.service", units)
        self.assertIn("volta-doctor-hbm.service", units)
        self.assertIn("volta-doctor-guard.service", units)
        self.assertIn("--sbe-trip 1 --sbe-action stepdown", units["volta-doctor-guard.service"])
        self.assertIn("Before=nvidia-persistenced.service", units["volta-doctor-vbios.service"])


if __name__ == "__main__":
    unittest.main()
