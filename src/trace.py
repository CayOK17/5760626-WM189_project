"""Worked example of the backtracking search on a small subset of tasks.

Run from the project root with:  python -m src.trace 5760626

The real backtracking code runs on 8 tasks that form a dependency-closed
subset of the main data, with the limits cut to 16 hours and 5 tasks. Every
include, skip and prune decision it makes is recorded and saved, so the
search can be followed by hand.
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from src.graph import DependencyGraph
from src.loader import load_dataset
from src.scoring import compute_adjusted_scores
from src.strategies import backtracking_strategy

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
TRACE_TASKS = ("T003", "T004", "T006", "T010", "T027", "T031", "T032", "T041")
TRACE_HOURS = 16
TRACE_TASK_LIMIT = 5


def subset_dataset(dataset, graph, task_ids, available_hours, max_tasks):
    """Build a smaller dataset from a dependency-closed set of tasks.

    Args:
        dataset: The full Dataset.
        graph: The full DependencyGraph.
        task_ids: Task IDs to keep. Must include every prerequisite.
        available_hours: Hour limit for the subset.
        max_tasks: Task-count limit for the subset.

    Returns:
        A new Dataset holding only those tasks and the dependencies between
        them. The original is not changed.

    Raises:
        ValueError: If a kept task has a prerequisite outside the subset.
    """
    keep = set(task_ids)
    missing = graph.closure(keep) - keep
    if missing:
        raise ValueError(f"Subset is not dependency-closed, missing: {sorted(missing)}")
    return replace(
        dataset,
        tasks={t: v for t, v in dataset.tasks.items() if t in keep},
        dependencies=[e for e in dataset.dependencies if e[0] in keep and e[1] in keep],
        policy=replace(dataset.policy, available_hours=available_hours,
                       max_tasks=max_tasks),
        label="trace",
    )


def run_trace(dataset):
    """Run backtracking with tracing on the trace subset.

    Args:
        dataset: The full main Dataset.

    Returns:
        A tuple (subset, graph, scores, result, trace_lines).
    """
    full_graph = DependencyGraph.from_dataset(dataset)
    subset = subset_dataset(dataset, full_graph, TRACE_TASKS, TRACE_HOURS,
                            TRACE_TASK_LIMIT)
    graph = DependencyGraph.from_dataset(subset)
    scores = compute_adjusted_scores(subset, graph)
    trace = []
    result = backtracking_strategy(subset, graph, scores, trace=trace)
    return subset, graph, scores, result, trace


def report_lines(subset, graph, scores, result, trace):
    """Format the trace and its setup as text lines.

    Args:
        subset: The trace Dataset.
        graph: Its DependencyGraph.
        scores: Its adjusted scores.
        result: The SelectionResult.
        trace: The trace lines recorded by the search.

    Returns:
        A list of text lines.
    """
    policy = subset.policy
    lines = ["Backtracking trace on an 8-task subset of the main data",
             "=" * 55, "",
             f"Limits: {policy.available_hours} hours, {policy.max_tasks} tasks. "
             f"Mandatory: {', '.join(subset.mandatory_ids)}.",
             "Dependencies: " + ", ".join(f"{a} -> {b}" for a, b in subset.dependencies),
             "Tasks are tried in topological order: " + ", ".join(graph.topological_order()),
             "Scores are recomputed on this subset, so they differ from the full run.",
             "", "task   hours  base_value  mandatory  adjusted",
             ]
    for task_id in graph.topological_order():
        task = subset.tasks[task_id]
        lines.append(f"{task_id:<6} {task.duration:>5}  {task.base_value:>10}  "
                     f"{'yes' if task.mandatory else 'no':>9}  "
                     f"{scores[task_id].total:>8.2f}")
    lines += ["", "Search (indentation shows depth; value is the adjusted score so far):", ""]
    lines.extend(trace)
    lines += ["", f"Selected: {', '.join(result.selected_ids)}",
              f"Total: {result.task_count} tasks, {result.total_hours} hours, "
              f"adjusted score {result.total_score:.2f}",
              f"Mandatory selected: {result.mandatory_selected} of {result.mandatory_total}"]
    lines.extend(f"  {key}: {value}" for key, value in result.details.items())
    lines.append(f"Validity: {'VALID' if result.valid else 'INVALID'}")
    return lines


def write_trace(dataset, output_dir=OUTPUT_DIR):
    """Run the trace and save it.

    Args:
        dataset: The full main Dataset.
        output_dir: Folder to write into.

    Returns:
        A tuple (path, lines).
    """
    subset, graph, scores, result, trace = run_trace(dataset)
    lines = report_lines(subset, graph, scores, result, trace)
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"trace_backtracking_{dataset.student_id}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, lines


def main(argv=None):
    """Run the trace, print it and save it."""
    parser = argparse.ArgumentParser(description="Trace backtracking on a small subset.")
    parser.add_argument("student_id")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    args = parser.parse_args(argv)
    dataset = load_dataset(Path(args.data_dir), args.student_id)
    path, lines = write_trace(dataset)
    print("\n".join(lines))
    print(f"\nSaved to {path.name} in the outputs folder")
    return 0


if __name__ == "__main__":
    sys.exit(main())