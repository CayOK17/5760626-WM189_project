"""Checks for the backtracking trace example.

Run from the project root with:  python -m unittest discover tests
"""

import itertools
import tempfile
import unittest
from pathlib import Path

from src.graph import DependencyGraph
from src.loader import load_dataset
from src.trace import run_trace, subset_dataset, write_trace

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
STUDENT_ID = "5760626"


class TraceExample(unittest.TestCase):
    """The recorded search on the 8-task subset."""

    @classmethod
    def setUpClass(cls):
        """Run the traced search once."""
        cls.dataset = load_dataset(DATA_DIR, STUDENT_ID)
        cls.subset, cls.graph, cls.scores, cls.result, cls.trace = run_trace(cls.dataset)

    def test_known_result(self):
        """The search selects T003, T004, T006, T010, T041 at 509.16."""
        self.assertEqual(sorted(self.result.selected_ids),
                         ["T003", "T004", "T006", "T010", "T041"])
        self.assertAlmostEqual(self.result.total_score, 509.16, places=2)
        self.assertEqual(self.result.total_hours, 16)
        self.assertTrue(self.result.valid)
        self.assertEqual(self.result.details["Proven optimal"], "yes")

    def test_matches_brute_force(self):
        """No valid selection of the 8 tasks scores higher."""
        best = None
        ids = list(self.subset.tasks)
        for size in range(len(ids) + 1):
            for combo in itertools.combinations(ids, size):
                hours = sum(self.subset.tasks[t].duration for t in combo)
                if hours > 16 or size > 5 or self.graph.validate_selection(
                        combo, self.graph.topological_order(nodes=set(combo))):
                    continue
                if sum(self.subset.tasks[t].mandatory for t in combo) < 1:
                    continue
                total = sum(self.scores[t].total for t in combo)
                best = total if best is None else max(best, total)
        self.assertAlmostEqual(best, self.result.total_score, places=6)

    def test_trace_shows_every_decision_type(self):
        """Include, skip, dependency, hour, bound and mandatory decisions all appear."""
        text = "\n".join(self.trace)
        for phrase in ("include T", "skip T", "a prerequisite was skipped",
                       "would exceed available_hours", "PRUNE bound",
                       "PRUNE mandatory", "NEW BEST"):
            self.assertIn(phrase, text)

    def test_two_improvements_recorded(self):
        """The search finds a first best, then a better one."""
        self.assertEqual(sum("NEW BEST" in line for line in self.trace), 2)
        self.assertEqual(self.result.details["Improvements found"], 2)

    def test_subset_is_dependency_closed(self):
        """Every prerequisite of every subset task is in the subset."""
        full = DependencyGraph.from_dataset(self.dataset)
        self.assertEqual(full.closure(self.subset.tasks), set(self.subset.tasks))

    def test_unclosed_subset_is_rejected(self):
        """Keeping T006 without its prerequisites raises ValueError."""
        full = DependencyGraph.from_dataset(self.dataset)
        with self.assertRaises(ValueError):
            subset_dataset(self.dataset, full, ["T006"], 16, 5)

    def test_report_is_written(self):
        """The trace file is saved and contains the search and the result."""
        with tempfile.TemporaryDirectory() as folder:
            path, _ = write_trace(self.dataset, folder)
            text = path.read_text(encoding="utf-8")
        self.assertIn("NEW BEST", text)
        self.assertIn("Selected: T003, T004, T006, T010, T041", text)


if __name__ == "__main__":
    unittest.main()