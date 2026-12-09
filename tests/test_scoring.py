"""Checks for the adjusted scoring module.

Run from the project root with:  python -m unittest discover tests
"""

import unittest
from dataclasses import replace
from pathlib import Path

from src.graph import DependencyGraph
from src.loader import load_dataset
from src.models import Task
from src.scoring import (
    compute_adjusted_scores, deadline_bonuses, rank_tasks, tie_break_key,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
STUDENT_ID = "5760626"


class ScoringOnRealData(unittest.TestCase):
    """Checks that use the generated main dataset."""

    @classmethod
    def setUpClass(cls):
        """Load the dataset, graph and scores once."""
        cls.dataset = load_dataset(DATA_DIR, STUDENT_ID)
        cls.graph = DependencyGraph.from_dataset(cls.dataset)
        cls.scores = compute_adjusted_scores(cls.dataset, cls.graph)

    def test_every_task_is_scored_and_positive(self):
        """All 42 tasks get a score and none is zero or negative."""
        self.assertEqual(len(self.scores), 42)
        self.assertTrue(all(s.total > 0 for s in self.scores.values()))

    def test_hand_calculated_score_for_t001(self):
        """T001 matches a hand calculation of the formula.

        value 97*1.27 = 123.19; deadline bonus (70-60)/59*100 = 16.949
        times 0.91 = 15.424; unlock 4*7 = 28; difficulty 7*0.93 = 6.51;
        risk 5*1.11 = 5.55; total 154.554.
        """
        self.assertAlmostEqual(self.scores["T001"].total, 154.554, places=3)
        self.assertEqual(self.scores["T001"].unlock_count, 4)

    def test_mandatory_bonus_applied_only_to_mandatory_tasks(self):
        """T029 (mandatory) gets the 20 point bonus, T001 does not."""
        self.assertEqual(self.scores["T029"].mandatory_part, 20.0)
        self.assertEqual(self.scores["T001"].mandatory_part, 0.0)

    def test_deadline_bonus_range(self):
        """The earliest deadline scores 100 and the latest scores 0."""
        bonuses = deadline_bonuses(self.dataset.tasks)
        self.assertAlmostEqual(bonuses["T011"], 100.0)
        self.assertAlmostEqual(bonuses["T009"], 0.0)

    def test_ranking_is_deterministic_and_complete(self):
        """Ranking twice gives the same full list of 42 tasks."""
        first = rank_tasks(self.dataset, self.scores)
        second = rank_tasks(self.dataset, self.scores)
        self.assertEqual(first, second)
        self.assertEqual(sorted(first), sorted(self.dataset.tasks))


class ScoringEdgeCases(unittest.TestCase):
    """Checks on small hand-built datasets."""

    def test_equal_deadlines_give_zero_bonus(self):
        """With no deadline spread, nobody gets an urgency bonus."""
        dataset = load_dataset(DATA_DIR, STUDENT_ID, greedy_failure=True)
        tasks = {
            k: Task(**{**t.__dict__, "deadline": 10})
            for k, t in dataset.tasks.items()
        }
        self.assertEqual(set(deadline_bonuses(tasks).values()), {0.0})

    def test_tie_break_prefers_higher_base_value(self):
        """The policy tie-break puts the higher base_value first."""
        dataset = load_dataset(DATA_DIR, STUDENT_ID, greedy_failure=True)
        high = dataset.tasks["GF2"]
        low = replace(high, task_id="X", base_value=high.base_value - 1)
        rule = dataset.policy.tie_break_rule
        self.assertLess(tie_break_key(rule, high), tie_break_key(rule, low))

    def test_unsupported_tie_break_rule_is_rejected(self):
        """An unknown rule raises instead of being ignored silently."""
        dataset = load_dataset(DATA_DIR, STUDENT_ID, greedy_failure=True)
        with self.assertRaises(ValueError):
            tie_break_key("something_else", dataset.tasks["GF1"])


if __name__ == "__main__":
    unittest.main()