"""Quick checks for the dependency graph module.

Run from the project root with:  python -m unittest discover tests
"""

import unittest
from pathlib import Path

from src.graph import CycleError, DependencyGraph, total_duration
from src.loader import load_dataset

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
STUDENT_ID = "5760626"


class GraphOnRealData(unittest.TestCase):
    """Checks that use the generated main dataset."""

    @classmethod
    def setUpClass(cls):
        """Load the main dataset and build its graph once."""
        cls.dataset = load_dataset(DATA_DIR, STUDENT_ID)
        cls.graph = DependencyGraph.from_dataset(cls.dataset)

    def test_graph_size_and_no_cycle(self):
        """The real graph has 47 edges and no cycle."""
        self.assertEqual(self.graph.edge_count, 47)
        self.assertIsNone(self.graph.find_cycle())

    def test_topological_order_respects_every_edge(self):
        """Every prerequisite appears before its successor."""
        order = self.graph.topological_order()
        self.assertEqual(len(order), 42)
        self.assertEqual(self.graph.validate_selection(order, order), [])

    def test_mandatory_closure(self):
        """The six mandatory tasks need 16 tasks and 80 hours together."""
        closure = self.graph.closure(self.dataset.mandatory_ids)
        self.assertEqual(len(closure), 16)
        self.assertEqual(total_duration(self.dataset.tasks, closure), 80)

    def test_missing_prerequisite_is_reported(self):
        """Selecting T020 without T004 is flagged."""
        problems = self.graph.validate_selection(["T020"])
        self.assertTrue(any("T004" in p for p in problems))

    def test_bad_order_is_reported(self):
        """Putting T020 before its prerequisite T004 is flagged."""
        chosen = self.graph.closure(["T020"])
        order = self.graph.topological_order(chosen)
        order.remove("T004")
        order.append("T004")
        problems = self.graph.validate_selection(chosen, order)
        self.assertTrue(any("T004 must come before" in p for p in problems))


class CycleDetection(unittest.TestCase):
    """Checks on small artificial graphs."""

    def test_three_task_cycle(self):
        """T001 -> T002 -> T003 -> T001 is detected and named."""
        ids = ["T001", "T002", "T003", "T004"]
        edges = [("T001", "T002"), ("T002", "T003"), ("T003", "T001")]
        graph = DependencyGraph(ids, edges)
        cycle = graph.find_cycle()
        self.assertEqual(cycle[0], cycle[-1])
        self.assertEqual(set(cycle), {"T001", "T002", "T003"})
        with self.assertRaises(CycleError):
            graph.topological_order()

    def test_self_dependency(self):
        """A task that depends on itself counts as a cycle."""
        graph = DependencyGraph(["T001"], [("T001", "T001")])
        self.assertEqual(graph.find_cycle(), ["T001", "T001"])


if __name__ == "__main__":
    unittest.main()