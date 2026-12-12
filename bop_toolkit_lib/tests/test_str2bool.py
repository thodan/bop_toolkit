import argparse
import unittest

from bop_toolkit_lib import misc


class TestStr2Bool(unittest.TestCase):
    def test_values(self):
        for v in ("1", "True", "true", "yes", True):
            self.assertIs(misc.str2bool(v), True)
        for v in ("0", "False", "false", "no", False):
            self.assertIs(misc.str2bool(v), False)
        with self.assertRaises(argparse.ArgumentTypeError):
            misc.str2bool("maybe")

    def test_flag_false_is_false(self):
        # eval_bop19_pose.py passes "--vsd_normalized_by_diameter=False"
        # to eval_calc_errors.py.
        parser = argparse.ArgumentParser()
        parser.add_argument(
            "--vsd_normalized_by_diameter", default=True, type=misc.str2bool
        )
        args = parser.parse_args(["--vsd_normalized_by_diameter=False"])
        self.assertIs(args.vsd_normalized_by_diameter, False)
        self.assertIs(parser.parse_args([]).vsd_normalized_by_diameter, True)


if __name__ == "__main__":
    unittest.main()
