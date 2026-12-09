"""Checks for the backtracking strategy.

Run from the project root with:  python -m unittest discover tests
"""

import unittest
from dataclasses import replace
from pathlib import Path

from src.graph import CycleError, DependencyGraph
from src.loader import load_dataset
from src.scoring import compute_adjusted_scores
from src.strategies import (
    backtracking_strategy, greedy_strategy, task_values,
)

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


def with_policy(dataset, **changes):
    """Return a copy of a dataset with some policy fields replaced.

    Args:
        dataset: The Dataset to copy.
        **changes: Policy fields to override.

    Returns:
        A new Dataset.
    """
    return replace(dataset, policy=replace(dataset.policy, **changes))


def brute_force_best(dataset, graph, values):
    """Find the best valid selection by checking every subset.

    A selection is valid if it is dependency-closed, within both limits, and
    includes the largest number of mandatory tasks that any valid selection
    can include.

    Args:
        dataset: The Dataset (small enough to enumerate).
        graph: The DependencyGraph.
        values: Mapping of task_id to the value being maximised.

    Returns:
        A tuple (best_value, max_mandatory_count).
    """
    ids = list(dataset.tasks)
    n = len(ids)
    index = {t: i for i, t in enumerate(ids)}
    pred = [sum(1 << index[p] for p in graph.predecessors(t)) for t in ids]
    policy = dataset.policy
    feasible = []
    for mask in range(1 << n):
        hours = count = mandatory = 0
        total = 0.0
        valid = True
        for i in range(n):
            if mask >> i & 1:
                if pred[i] & mask != pred[i]:
                    valid = False
                    break
                task = dataset.tasks[ids[i]]
                hours += task.duration
                count += 1
                mandatory += task.mandatory
                total += values[ids[i]]
        if valid and hours <= policy.available_hours and count <= policy.max_tasks:
            feasible.append((mandatory, total))
    top = max(m for m, _ in feasible)
    return max(v for m, v in feasible if m >= top), top


class BacktrackingOnMainData(unittest.TestCase):
    """Backtracking on the real dataset."""

    @classmethod
    def setUpClass(cls):
        """Run both strategies once."""
        cls.dataset, cls.graph, cls.scores = build()
        cls.result = backtracking_strategy(cls.dataset, cls.graph, cls.scores)
        cls.greedy = greedy_strategy(cls.dataset, cls.graph, cls.scores)

    def test_valid_and_proven_optimal(self):
        """The search completes over all 42 tasks and the result is valid."""
        self.assertTrue(self.result.valid, self.result.problems)
        self.assertEqual(self.result.details["Proven optimal"], "yes")
        self.assertIn("all 42 tasks", self.result.details["Search space"])

    def test_known_result(self):
        """Selection scores 2042.20 using 15 tasks and 73 hours."""
        self.assertAlmostEqual(self.result.total_score, 2042.20, places=2)
        self.assertEqual((self.result.task_count, self.result.total_hours), (15, 73))
        self.assertEqual(self.result.mandatory_selected, 5)

    def test_beats_greedy_and_the_hand_built_alternative(self):
        """It improves on greedy (1734.02) and on the 1856.57 alternative."""
        self.assertGreater(self.result.total_score, self.greedy.total_score)
        self.assertGreater(self.result.total_score, 1856.57)

    def test_leaves_out_t035_with_a_justified_reason(self):
        """The one mandatory task left out cannot fit alongside the rest."""
        notes = self.result.mandatory_notes
        self.assertEqual([n.task_id for n in notes], ["T035"])
        self.assertTrue(notes[0].justified)

    def test_pruning_is_effective(self):
        """The search visits a tiny fraction of the 2^42 possible selections."""
        self.assertLess(self.result.details["Nodes visited"], 100_000)

    def test_deterministic(self):
        """Two runs give the same selection and node count."""
        again = backtracking_strategy(self.dataset, self.graph, self.scores)
        self.assertEqual(again.selected_ids, self.result.selected_ids)
        self.assertEqual(again.details["Nodes visited"],
                         self.result.details["Nodes visited"])


class BacktrackingMatchesBruteForce(unittest.TestCase):
    """On a 14-task sub-problem, compare against checking every subset."""

    @classmethod
    def setUpClass(cls):
        """Build the sub-problem: a dependency-closed set of 14 tasks."""
        full, full_graph, _ = build()
        keep = full_graph.closure(
            ["T006", "T027", "T029", "T003", "T018", "T037", "T020"])
        tasks = {t: full.tasks[t] for t in full.tasks if t in keep}
        deps = [(p, s) for p, s in full.dependencies if p in tasks and s in tasks]
        base = replace(full, tasks=tasks, dependencies=deps)
        cls.dataset = with_policy(base, available_hours=35, max_tasks=9)
        cls.graph = DependencyGraph.from_dataset(cls.dataset)
        cls.scores = compute_adjusted_scores(cls.dataset, cls.graph)

    def check(self, objective):
        """Compare backtracking with brute force for one objective.

        Args:
            objective: "adjusted" or "base_value".
        """
        values = task_values(self.dataset, self.scores, objective)
        best, top = brute_force_best(self.dataset, self.graph, values)
        result = backtracking_strategy(
            self.dataset, self.graph, self.scores, objective=objective)
        self.assertEqual(len(self.dataset.tasks), 14)
        self.assertTrue(result.valid, result.problems)
        self.assertEqual(result.mandatory_selected, top)
        got = sum(values[t] for t in result.selected_ids)
        self.assertAlmostEqual(got, best, places=6)

    def test_adjusted_objective(self):
        """Backtracking equals the brute-force optimum on adjusted score."""
        self.check("adjusted")

    def test_base_value_objective(self):
        """Backtracking equals the brute-force optimum on base value."""
        self.check("base_value")


class BacktrackingGreedyFailure(unittest.TestCase):
    """The 4-task greedy-failure file at a capacity of 10 hours."""

    @classmethod
    def setUpClass(cls):
        """Load the file with available_hours set to 10."""
        dataset, _, _ = build(greedy_failure=True)
        cls.dataset = with_policy(dataset, available_hours=10)
        cls.graph = DependencyGraph.from_dataset(cls.dataset)
        cls.scores = compute_adjusted_scores(cls.dataset, cls.graph)

    def test_beats_greedy_on_base_value(self):
        """Backtracking finds GF2+GF3 (value 20); greedy only gets 19."""
        bt = backtracking_strategy(
            self.dataset, self.graph, self.scores, objective="base_value")
        gr = greedy_strategy(
            self.dataset, self.graph, self.scores, objective="base_value")
        self.assertEqual(bt.selected_ids, ("GF2", "GF3"))
        self.assertEqual(bt.total_value, 20)
        self.assertEqual(gr.total_value, 19)

    def test_matches_greedy_on_adjusted_score(self):
        """On adjusted score both strategies agree on GF1+GF2."""
        bt = backtracking_strategy(self.dataset, self.graph, self.scores)
        self.assertEqual(bt.selected_ids, ("GF1", "GF2"))


class BacktrackingEdgeCases(unittest.TestCase):
    """Constraint, safety and trace behaviour."""

    @classmethod
    def setUpClass(cls):
        """Load the main dataset."""
        cls.dataset, cls.graph, cls.scores = build()

    def test_one_hour_forces_the_one_hour_mandatory_task(self):
        """With 1 available hour only T029 (mandatory, 1 hour) fits."""
        tight = with_policy(self.dataset, available_hours=1)
        result = backtracking_strategy(tight, self.graph, self.scores)
        self.assertTrue(result.valid, result.problems)
        self.assertEqual(result.selected_ids, ("T029",))

    def test_node_limit_is_reported_not_hidden(self):
        """Stopping at a node limit marks the result as not proven optimal."""
        result = backtracking_strategy(
            self.dataset, self.graph, self.scores, max_nodes=10)
        self.assertIn("no", result.details["Proven optimal"])

    def test_cycle_stops_the_search(self):
        """A cyclic graph raises CycleError."""
        edges = [("T001", "T002"), ("T002", "T003"), ("T003", "T001")]
        cyclic = DependencyGraph(list(self.dataset.tasks), edges)
        with self.assertRaises(CycleError):
            backtracking_strategy(self.dataset, cyclic, self.scores)

    def test_trace_records_decisions(self):
        """A trace list receives include, skip, prune and best-solution lines."""
        dataset, graph, scores = build(greedy_failure=True)
        lines = []
        backtracking_strategy(
            with_policy(dataset, available_hours=10), graph, scores,
            objective="base_value", trace=lines)
        text = "\n".join(lines)
        for word in ("decide", "include", "skip", "NEW BEST", "PRUNE"):
            self.assertIn(word, text)

    def test_unsupported_objective_is_rejected(self):
        """An unknown objective raises ValueError."""
        with self.assertRaises(ValueError):
            backtracking_strategy(
                self.dataset, self.graph, self.scores, objective="other")


if __name__ == "__main__":
    unittest.main()