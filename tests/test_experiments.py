"""Checks that the five required tests run, pass and save their outputs.

Run from the project root with:  python -m unittest discover tests
"""

import tempfile
import unittest
from pathlib import Path

from src.experiments import run_all, time_runs, with_policy
from src.loader import load_dataset

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
STUDENT_ID = "5760626"


class RequiredTests(unittest.TestCase):
    """Run all five scenarios once with two timed runs each."""

    @classmethod
    def setUpClass(cls):
        """Run every scenario into a temporary folder."""
        cls.folder = tempfile.TemporaryDirectory()
        cls.outcomes = run_all(STUDENT_ID, DATA_DIR, cls.folder.name, repeats=2)

    @classmethod
    def tearDownClass(cls):
        """Remove the temporary folder."""
        cls.folder.cleanup()

    def test_five_tests_ran(self):
        """Exactly five tests are reported, numbered 1 to 5."""
        self.assertEqual([o.number for o in self.outcomes], [1, 2, 3, 4, 5])

    def test_every_check_passes(self):
        """No individual check failed in any test."""
        for outcome in self.outcomes:
            failed = [c.description for c in outcome.checks if not c.passed]
            self.assertEqual(failed, [], f"Test {outcome.number}")

    def test_reports_are_written(self):
        """Each test saved a non-empty report that ends in an overall verdict."""
        for outcome in self.outcomes:
            text = outcome.report_path.read_text(encoding="utf-8")
            self.assertIn("Overall: PASS", text)

    def test_schedule_files_saved_for_tests_with_schedules(self):
        """Tests 1, 2, 3 and 5 save schedule files for both strategies."""
        for folder in ("test1_normal", "test2_constrained",
                       "test3_dependencies", "test5_greedy_failure"):
            files = sorted(p.name for p in (Path(self.folder.name) / folder).iterdir())
            self.assertEqual(len(files), 6, folder)

    def test_cycle_test_saves_no_schedule(self):
        """Test 4 only writes a report, because no schedule can exist."""
        self.assertFalse((Path(self.folder.name) / "test4_cycle").exists())


class Helpers(unittest.TestCase):
    """The small helper functions."""

    def test_time_runs_counts_runs(self):
        """Timing reports the number of runs and ordered statistics."""
        timing = time_runs(lambda: None, 5)
        self.assertEqual(timing["runs"], 5)
        self.assertLessEqual(timing["min"], timing["max"])

    def test_with_policy_does_not_change_original(self):
        """Overriding the policy returns a copy and leaves the original alone."""
        dataset = load_dataset(DATA_DIR, STUDENT_ID)
        changed = with_policy(dataset, available_hours=10)
        self.assertEqual(changed.policy.available_hours, 10)
        self.assertEqual(dataset.policy.available_hours, 76)


if __name__ == "__main__":
    unittest.main()