"""Checks for the mandatory task handling module.

Run from the project root with:  python -m unittest discover tests
"""

import unittest
from dataclasses import replace
from pathlib import Path

from src.graph import CycleError, DependencyGraph, total_duration
from src.loader import load_dataset
from src.mandatory import (
    analyse_mandatory, count_selected_mandatory, explain_mandatory_exclusions,
)
from src.scoring import compute_adjusted_scores

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
STUDENT_ID = "5760626"


class MandatoryOnRealData(unittest.TestCase):
    """Checks that use the generated main dataset."""

    @classmethod
    def setUpClass(cls):
        """Load the dataset, graph, scores and analysis once."""
        cls.dataset = load_dataset(DATA_DIR, STUDENT_ID)
        cls.graph = DependencyGraph.from_dataset(cls.dataset)
        cls.scores = compute_adjusted_scores(cls.dataset, cls.graph)
        cls.analysis = analyse_mandatory(cls.dataset, cls.graph, cls.scores)

    def test_not_all_mandatory_tasks_fit(self):
        """The full closure needs 16 tasks and 80 hours, so not all fit."""
        self.assertFalse(self.analysis.all_fit)
        self.assertEqual(self.analysis.full_task_count, 16)
        self.assertEqual(self.analysis.full_hours, 80)

    def test_five_of_six_is_the_maximum(self):
        """Five mandatory tasks can be included; five combinations do it."""
        self.assertEqual(self.analysis.required_count, 5)
        self.assertEqual(len(self.analysis.options_at_max), 5)

    def test_best_option_matches_hand_analysis(self):
        """The top combination leaves out T027 and uses 15 tasks, 74 hours."""
        best = self.analysis.best_option
        self.assertEqual(best.mandatory_ids,
                         ("T006", "T021", "T029", "T035", "T040"))
        self.assertEqual((best.task_count, best.hours), (15, 74))
        self.assertAlmostEqual(best.score, 1734.02, places=2)

    def test_forced_set_is_dependency_closed_and_within_limits(self):
        """The recommended starting set is valid on its own."""
        forced = self.analysis.forced_ids
        self.assertEqual(self.graph.validate_selection(forced), [])
        self.assertLessEqual(len(forced), self.dataset.policy.max_tasks)
        self.assertLessEqual(total_duration(self.dataset.tasks, forced),
                             self.dataset.policy.available_hours)

    def test_exclusion_of_t027_is_justified(self):
        """T027 cannot be added to the forced set without breaking a limit."""
        notes = explain_mandatory_exclusions(
            self.dataset, self.graph, self.analysis.forced_ids)
        self.assertEqual([n.task_id for n in notes], ["T027"])
        self.assertTrue(notes[0].justified)
        self.assertIn("16 tasks and 80 hours", notes[0].reason)

    def test_unjustified_exclusion_is_flagged(self):
        """Leaving T040 out of a tiny selection is reported as unjustified."""
        notes = explain_mandatory_exclusions(self.dataset, self.graph, ["T021"])
        t040 = [n for n in notes if n.task_id == "T040"][0]
        self.assertFalse(t040.justified)

    def test_forced_set_is_not_always_the_best_selection(self):
        """A different valid selection with 5 mandatory tasks scores higher.

        This is why strategies may search beyond the recommended set.
        """
        alt = self.graph.closure(["T021", "T027", "T029", "T035", "T040"])
        alt |= {"T003", "T014"}
        self.assertEqual(self.graph.validate_selection(alt), [])
        self.assertLessEqual(len(alt), self.dataset.policy.max_tasks)
        self.assertLessEqual(total_duration(self.dataset.tasks, alt),
                             self.dataset.policy.available_hours)
        self.assertEqual(count_selected_mandatory(self.dataset, alt), 5)
        alt_score = sum(self.scores[t].total for t in alt)
        self.assertGreater(alt_score, self.analysis.best_option.score)


class MandatoryEdgeCases(unittest.TestCase):
    """Checks on modified copies of the data."""

    @classmethod
    def setUpClass(cls):
        """Load the dataset once."""
        cls.dataset = load_dataset(DATA_DIR, STUDENT_ID)
        cls.graph = DependencyGraph.from_dataset(cls.dataset)
        cls.scores = compute_adjusted_scores(cls.dataset, cls.graph)

    def test_no_mandatory_tasks(self):
        """A dataset without mandatory tasks reports a trivially fine result."""
        gf = load_dataset(DATA_DIR, STUDENT_ID, greedy_failure=True)
        graph = DependencyGraph.from_dataset(gf)
        analysis = analyse_mandatory(gf, graph, compute_adjusted_scores(gf, graph))
        self.assertTrue(analysis.all_fit)
        self.assertEqual(analysis.required_count, 0)
        self.assertEqual(analysis.forced_ids, frozenset())

    def test_tight_hours_leave_only_the_one_hour_task(self):
        """With 1 available hour only T029 can be included, others reported."""
        tight = replace(self.dataset,
                        policy=replace(self.dataset.policy, available_hours=1))
        analysis = analyse_mandatory(tight, self.graph, self.scores)
        self.assertEqual(analysis.required_count, 1)
        self.assertEqual(analysis.best_option.mandatory_ids, ("T029",))
        self.assertTrue(any("T035 cannot be included even on its own" in m
                            for m in analysis.messages))

    def test_cycle_is_reported_not_ignored(self):
        """A cyclic dependency graph stops the analysis with CycleError."""
        edges = [("T001", "T002"), ("T002", "T003"), ("T003", "T001")]
        cyclic = DependencyGraph(list(self.dataset.tasks), edges)
        with self.assertRaises(CycleError):
            analyse_mandatory(self.dataset, cyclic, self.scores)

    def test_unsupported_rule_is_rejected(self):
        """An unknown mandatory_rule raises instead of being ignored."""
        other = replace(self.dataset,
                        policy=replace(self.dataset.policy, mandatory_rule="x"))
        with self.assertRaises(ValueError):
            analyse_mandatory(other, self.graph, self.scores)


if __name__ == "__main__":
    unittest.main()