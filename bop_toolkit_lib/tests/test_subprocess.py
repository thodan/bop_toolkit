"""Checks for subprocess failure diagnostics used by evaluation scripts."""

import multiprocessing
import os
import shlex
import signal
import sys
import unittest
from unittest.mock import patch

from bop_toolkit_lib import common_utils, misc


class TestSubprocess(unittest.TestCase):
    def test_success(self):
        common_utils.run_subprocess([sys.executable, "-c", "pass"], "Evaluation failed")

    def test_exit_code_and_quoted_command(self):
        command = [sys.executable, "-c", "raise SystemExit(7)", "path with spaces"]
        with self.assertRaises(RuntimeError) as raised:
            common_utils.run_subprocess(command, "Evaluation failed")
        self.assertIn("Evaluation failed: exit code 7.", str(raised.exception))
        displayed_command = str(raised.exception).split("\nCommand: ", 1)[1]
        self.assertEqual(shlex.split(displayed_command), command)

    @unittest.skipUnless(os.name == "posix", "Negative signal return codes require POSIX")
    def test_signal(self):
        command = [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGTERM)"]
        with self.assertRaisesRegex(RuntimeError, r"signal 15 \(SIGTERM\)"):
            common_utils.run_subprocess(command, "Evaluation failed")

    def test_unknown_signal(self):
        with patch.object(common_utils.subprocess, "call", return_value=-999):
            with self.assertRaisesRegex(RuntimeError, r"signal 999 \(unknown signal\)"):
                common_utils.run_subprocess(["command"], "Evaluation failed")

    def test_startup_error(self):
        with patch.object(common_utils.subprocess, "call", side_effect=FileNotFoundError):
            with self.assertRaises(FileNotFoundError):
                common_utils.run_subprocess(["missing-command"], "Evaluation failed")

    def test_parallel_worker_failure(self):
        with multiprocessing.Pool(1) as pool:
            result = pool.map_async(misc.run_command, [[sys.executable, "-c", "raise SystemExit(7)"]])
            pool.close()
            pool.join()
            with self.assertRaisesRegex(RuntimeError, "exit code 7"):
                result.get()


if __name__ == "__main__":
    unittest.main()
