"""Checks for schedule building and the output files.

Run from the project root with:  python -m unittest discover tests
"""

import csv
import itertools
import tempfile
import unittest
from pathlib import Path

from src.graph import CycleError, DependencyGraph
from src.loader import load_dataset
from src.schedule import (
    build_schedule, effective_deadlines, write_outputs,
)
from src.scoring import compute_adjusted_scores
from src.strategies import backtracking_strategy, greedy_strategy

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
STUDENT_ID = "5760626"


def build():
    """Load the main dataset with its graph and scores.

    Returns:
        A tuple (dataset, graph, scores).
    """
    dataset = load_dataset(DATA_DIR, STUDENT_ID)
    graph = DependencyGraph.from_dataset(dataset)
    return dataset, graph, compute_adjusted_scores(dataset, graph)


class ScheduleOnMainData(unittest.TestCase):
    """The schedule built from the backtracking result."""

    @classmethod
    def setUpClass(cls):
        """Run backtracking and build its schedule once."""
        cls.dataset, cls.graph, cls.scores = build()
        cls.result = backtracking_strategy(cls.dataset, cls.graph, cls.scores)
        cls.schedule = build_schedule(cls.dataset, cls.graph, cls.result.selected_ids)

    def test_valid_and_complete(self):
        """The schedule is valid and contains exactly the selected tasks."""
        self.assertTrue(self.schedule.valid, self.schedule.problems)
        self.assertEqual(sorted(self.schedule.order), sorted(self.result.selected_ids))
        self.assertEqual(len(self.schedule.items), 15)

    def test_every_prerequisite_comes_first(self):
        """For every dependency inside the selection, the prerequisite is earlier."""
        position = {t: i for i, t in enumerate(self.schedule.order)}
        checked = 0
        for pred, succ in self.dataset.dependencies:
            if pred in position and succ in position:
                self.assertLess(position[pred], position[succ], (pred, succ))
                checked += 1
        self.assertGreater(checked, 0)

    def test_known_dependency_chain(self):
        """T041 comes before T004, which comes before T006."""
        position = {t: i for i, t in enumerate(self.schedule.order)}
        self.assertLess(position["T041"], position["T004"])
        self.assertLess(position["T004"], position["T006"])

    def test_times_are_contiguous(self):
        """Each task starts when the previous one finishes; total is 73 hours."""
        clock = 0
        for item in self.schedule.items:
            self.assertEqual(item.start, clock)
            clock = item.finish
        self.assertEqual(clock, self.result.total_hours)
        self.assertEqual(self.schedule.total_hours, 73)

    def test_deadline_statistics(self):
        """11 of 15 tasks finish after their own deadline, by up to 32 hours."""
        late = [i for i in self.schedule.items if i.finish > i.deadline]
        self.assertEqual(len(late), self.schedule.late_count)
        self.assertEqual(self.schedule.late_count, 11)
        self.assertEqual(self.schedule.max_lateness, 32)

    def test_effective_deadlines_are_tightened_consistently(self):
        """An effective deadline never exceeds the task's own deadline."""
        effective = effective_deadlines(
            self.dataset, self.graph, set(self.result.selected_ids))
        for task_id, value in effective.items():
            self.assertLessEqual(value, self.dataset.tasks[task_id].deadline)

    def test_deterministic(self):
        """Building twice gives the same order."""
        again = build_schedule(self.dataset, self.graph, self.result.selected_ids)
        self.assertEqual(again.order, self.schedule.order)


class ScheduleMinimisesMaximumLateness(unittest.TestCase):
    """Compare the ordering rule with every possible valid order."""

    @classmethod
    def setUpClass(cls):
        """Load the main dataset."""
        cls.dataset, cls.graph, _ = build()

    def best_possible(self, selection):
        """Return the smallest maximum lateness over all valid orders.

        Args:
            selection: A dependency-closed set of task IDs.

        Returns:
            The smallest achievable maximum lateness in hours.
        """
        best = None
        for perm in itertools.permutations(selection):
            if self.graph.validate_selection(selection, perm):
                continue
            clock = 0
            worst = None
            for task_id in perm:
                task = self.dataset.tasks[task_id]
                clock += task.duration
                lateness = clock - task.deadline
                worst = lateness if worst is None else max(worst, lateness)
            best = worst if best is None else min(best, worst)
        return best

    def check(self, seeds):
        """Check the schedule against brute force for one selection.

        Args:
            seeds: Tasks whose closure forms the selection.
        """
        selection = self.graph.closure(seeds)
        self.assertEqual(len(selection), 7)
        schedule = build_schedule(self.dataset, self.graph, selection)
        mine = max(i.finish - i.deadline for i in schedule.items)
        self.assertEqual(mine, self.best_possible(selection))

    def test_mandatory_group(self):
        """Seven tasks around T006, T021, T027 and T029."""
        self.check(["T006", "T021", "T027", "T029"])

    def test_dependency_chain_group(self):
        """Seven tasks in the chain leading to T020."""
        self.check(["T020"])


class ScheduleErrors(unittest.TestCase):
    """Invalid inputs are reported, not hidden."""

    @classmethod
    def setUpClass(cls):
        """Load the main dataset."""
        cls.dataset, cls.graph, _ = build()

    def test_cycle_raises(self):
        """A cyclic dependency graph raises CycleError."""
        edges = [("T001", "T002"), ("T002", "T003"), ("T003", "T001")]
        cyclic = DependencyGraph(list(self.dataset.tasks), edges)
        with self.assertRaises(CycleError):
            build_schedule(self.dataset, cyclic, ["T001", "T002", "T003"])

    def test_oversized_selection_is_flagged(self):
        """Scheduling all 42 tasks breaks both limits and says so."""
        schedule = build_schedule(self.dataset, self.graph, list(self.dataset.tasks))
        self.assertFalse(schedule.valid)
        text = " ".join(schedule.problems)
        self.assertIn("available_hours", text)
        self.assertIn("max_tasks", text)

    def test_missing_prerequisite_is_flagged(self):
        """A selection missing a prerequisite is reported as invalid."""
        schedule = build_schedule(self.dataset, self.graph, ["T020"])
        self.assertFalse(schedule.valid)


class OutputFiles(unittest.TestCase):
    """The selected, rejected and summary files."""

    @classmethod
    def setUpClass(cls):
        """Write the files for both strategies into a temporary folder."""
        cls.dataset, cls.graph, cls.scores = build()
        cls.folder = tempfile.TemporaryDirectory()
        cls.paths = {}
        for strategy in (greedy_strategy, backtracking_strategy):
            result = strategy(cls.dataset, cls.graph, cls.scores)
            schedule = build_schedule(cls.dataset, cls.graph, result.selected_ids)
            cls.paths[result.strategy] = write_outputs(
                cls.dataset, cls.graph, cls.scores, result, schedule, cls.folder.name)

    @classmethod
    def tearDownClass(cls):
        """Remove the temporary folder."""
        cls.folder.cleanup()

    def rows(self, path):
        """Read a CSV file into a list of rows.

        Args:
            path: The CSV path.

        Returns:
            A list of rows including the header.
        """
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.reader(handle))

    def test_files_are_written_for_both_strategies(self):
        """Each strategy produces a schedule, rejected and summary file."""
        for paths in self.paths.values():
            self.assertEqual(len(paths), 3)
            self.assertTrue(all(p.exists() for p in paths))

    def test_row_counts(self):
        """15 selected and 27 rejected tasks, plus a header row each."""
        schedule, rejected, _ = self.paths["backtracking"]
        self.assertEqual(len(self.rows(schedule)), 16)
        self.assertEqual(len(self.rows(rejected)), 28)

    def test_every_rejected_task_has_a_reason(self):
        """The reason column is never empty."""
        _, rejected, _ = self.paths["backtracking"]
        for row in self.rows(rejected)[1:]:
            self.assertTrue(row[-1].strip())

    def test_selected_and_rejected_partition_all_tasks(self):
        """Every task appears in exactly one of the two files."""
        schedule, rejected, _ = self.paths["backtracking"]
        chosen = {r[1] for r in self.rows(schedule)[1:]}
        dropped = {r[0] for r in self.rows(rejected)[1:]}
        self.assertFalse(chosen & dropped)
        self.assertEqual(chosen | dropped, set(self.dataset.tasks))

    def test_summary_states_validity(self):
        """The summary file carries both validity status lines."""
        text = self.paths["backtracking"][2].read_text(encoding="utf-8")
        self.assertIn("Validity: VALID", text)
        self.assertIn("Schedule validity: VALID", text)
        self.assertIn("Mandatory T035 left out", text)


if __name__ == "__main__":
    unittest.main()