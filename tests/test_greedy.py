"""Checks for the shared result format and the greedy baseline.

Run from the project root with:  python -m unittest discover tests
"""

import unittest
from dataclasses import replace
from pathlib import Path

from src.graph import CycleError, DependencyGraph
from src.loader import load_dataset
from src.results import evaluate_selection
from src.scoring import compute_adjusted_scores
from src.strategies import greedy_strategy, task_values

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
STUDENT_ID = "5760626"


def build(greedy_failure=False):
    """Load a dataset with its graph and scores.

    Args:
        greedy_failure: If True load the 4-task greedy-failure files.

    Returns:
        A tuple (dataset, graph, scores).
    """
    dataset = load_dataset(DATA_DIR, STUDENT_ID, greedy_failure=greedy_failure)
    graph = DependencyGraph.from_dataset(dataset)
    return dataset, graph, compute_adjusted_scores(dataset, graph)


class GreedyOnMainData(unittest.TestCase):
    """Greedy on the real dataset."""

    @classmethod
    def setUpClass(cls):
        """Run greedy once."""
        cls.dataset, cls.graph, cls.scores = build()
        cls.result = greedy_strategy(cls.dataset, cls.graph, cls.scores)

    def test_result_is_valid_and_within_limits(self):
        """The selection is valid and respects both policy limits."""
        r = self.result
        self.assertTrue(r.valid, r.problems)
        self.assertLessEqual(r.task_count, 15)
        self.assertLessEqual(r.total_hours, 76)

    def test_matches_recommended_mandatory_set(self):
        """The recommended set fills all 15 slots, so nothing more is added."""
        self.assertEqual(self.result.task_count, 15)
        self.assertEqual(self.result.total_hours, 74)
        self.assertAlmostEqual(self.result.total_score, 1734.02, places=2)
        self.assertEqual(self.result.mandatory_selected, 5)

    def test_left_out_mandatory_task_is_justified(self):
        """T027 is left out and the reason names the limits it would break."""
        notes = self.result.mandatory_notes
        self.assertEqual([n.task_id for n in notes], ["T027"])
        self.assertTrue(notes[0].justified)

    def test_every_unselected_task_has_a_reason(self):
        """All 27 unselected tasks are rejected with a reason."""
        r = self.result
        self.assertEqual(len(r.rejected), 27)
        self.assertTrue(all(reason for reason in r.rejected.values()))
        self.assertFalse(set(r.rejected) & set(r.selected_ids))

    def test_deterministic(self):
        """Running twice gives the same selection."""
        again = greedy_strategy(self.dataset, self.graph, self.scores)
        self.assertEqual(again.selected_ids, self.result.selected_ids)


class GreedyFillLogic(unittest.TestCase):
    """Greedy filling logic, with mandatory flags removed to leave room."""

    @classmethod
    def setUpClass(cls):
        """Clear every mandatory flag and run greedy."""
        dataset, _, _ = build()
        tasks = {k: replace(t, mandatory=False) for k, t in dataset.tasks.items()}
        cls.dataset = replace(dataset, tasks=tasks)
        cls.graph = DependencyGraph.from_dataset(cls.dataset)
        cls.scores = compute_adjusted_scores(cls.dataset, cls.graph)
        cls.result = greedy_strategy(cls.dataset, cls.graph, cls.scores)

    def test_valid_and_dependency_closed(self):
        """Bundles bring their prerequisites, so the result is valid."""
        self.assertTrue(self.result.valid, self.result.problems)

    def test_maximal(self):
        """Nothing more can be added: every rejection is a genuine misfit."""
        reasons = self.result.rejected.values()
        self.assertTrue(all(r.startswith("adding it") for r in reasons))

    def test_uses_most_of_the_capacity(self):
        """It fills the available hours or the task limit."""
        r = self.result
        self.assertTrue(r.task_count == 15 or r.total_hours >= 70)


class GreedyFailureCase(unittest.TestCase):
    """The 4-task greedy-failure file, at a tighter capacity of 10 hours."""

    @classmethod
    def setUpClass(cls):
        """Load the file with available_hours set to 10."""
        dataset, _, _ = build(greedy_failure=True)
        cls.dataset = replace(
            dataset, policy=replace(dataset.policy, available_hours=10))
        cls.graph = DependencyGraph.from_dataset(cls.dataset)
        cls.scores = compute_adjusted_scores(cls.dataset, cls.graph)

    def test_greedy_by_base_value_is_beaten(self):
        """Greedy picks GF1+GF2 (value 19); GF2+GF3 would give 20."""
        r = greedy_strategy(self.dataset, self.graph, self.scores,
                            objective="base_value")
        self.assertEqual(r.selected_ids, ("GF1", "GF2"))
        self.assertEqual(r.total_value, 19)
        better = evaluate_selection(
            self.dataset, self.graph, self.scores, {"GF2", "GF3"},
            "manual", "base_value", 0.0)
        self.assertTrue(better.valid)
        self.assertEqual(better.total_value, 20)

    def test_greedy_by_adjusted_score_is_not_beaten(self):
        """Under the adjusted score GF1+GF2 really is the best choice."""
        r = greedy_strategy(self.dataset, self.graph, self.scores)
        other = evaluate_selection(
            self.dataset, self.graph, self.scores, {"GF2", "GF3"},
            "manual", "adjusted", 0.0)
        self.assertEqual(r.selected_ids, ("GF1", "GF2"))
        self.assertGreater(r.total_score, other.total_score)


class ResultChecking(unittest.TestCase):
    """evaluate_selection must report invalid selections, not hide them."""

    @classmethod
    def setUpClass(cls):
        """Load the main dataset."""
        cls.dataset, cls.graph, cls.scores = build()

    def check(self, selected):
        """Evaluate a hand-made selection.

        Args:
            selected: Iterable of task IDs.

        Returns:
            The SelectionResult.
        """
        return evaluate_selection(self.dataset, self.graph, self.scores,
                                  selected, "manual", "adjusted", 0.0)

    def test_missing_prerequisite_is_invalid(self):
        """T020 without T004 is flagged."""
        r = self.check({"T020"})
        self.assertFalse(r.valid)
        self.assertTrue(any("T004" in p for p in r.problems))

    def test_too_many_hours_is_invalid(self):
        """Selecting everything breaks the hour and task limits."""
        r = self.check(list(self.dataset.tasks))
        self.assertFalse(r.valid)
        self.assertTrue(any("available_hours" in p for p in r.problems))
        self.assertTrue(any("max_tasks" in p for p in r.problems))

    def test_unknown_task_is_invalid(self):
        """An ID that is not in the dataset is reported."""
        r = self.check({"T999"})
        self.assertFalse(r.valid)


class GreedyErrors(unittest.TestCase):
    """Error handling."""

    def test_cycle_stops_greedy(self):
        """A cyclic graph raises CycleError instead of producing a schedule."""
        dataset, _, scores = build()
        edges = [("T001", "T002"), ("T002", "T003"), ("T003", "T001")]
        cyclic = DependencyGraph(list(dataset.tasks), edges)
        with self.assertRaises(CycleError):
            greedy_strategy(dataset, cyclic, scores)

    def test_unsupported_objective_is_rejected(self):
        """An unknown objective raises ValueError."""
        dataset, graph, scores = build()
        with self.assertRaises(ValueError):
            task_values(dataset, scores, "something")


if __name__ == "__main__":
    unittest.main()