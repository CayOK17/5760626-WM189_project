"""Entry point: load the generated datasets and print a basic summary.

Run from the project root with:  python -m src.main 5760626
"""

import argparse
import sys
from pathlib import Path
from src.graph import CycleError, DependencyGraph, total_duration
from src.loader import DataError, load_dataset
from src.scoring import compute_adjusted_scores, rank_tasks, write_scores_csv
from src.mandatory import analyse_mandatory
from src.results import describe_result
from src.strategies import greedy_strategy, backtracking_strategy
from src.schedule import build_schedule, write_outputs

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def summarise(dataset):
    """Print a basic summary of one loaded dataset.

    Args:
        dataset: The Dataset to describe.
    """
    tasks = list(dataset.tasks.values())
    in_graph = {t for edge in dataset.dependencies for t in edge}
    mandatory = [t for t in tasks if t.mandatory]
    policy = dataset.policy

    print(f"--- {dataset.label} dataset (student {dataset.student_id}) ---")
    print(f"Tasks: {len(tasks)}  |  total duration: {sum(t.duration for t in tasks)} hours")
    print(f"Dependency edges: {len(dataset.dependencies)}  |  "
          f"tasks in at least one edge: {len(in_graph)}")
    print(f"Mandatory tasks ({len(mandatory)}): "
          + ", ".join(f"{t.task_id} ({t.duration}h)" for t in mandatory))
    print(f"Policy: available_hours={policy.available_hours}, max_tasks={policy.max_tasks}")
    print(f"        weights: value={policy.weight_value}, deadline={policy.weight_deadline}, "
          f"risk={policy.weight_risk}, difficulty={policy.weight_difficulty}")
    print(f"        bonuses: unlock={policy.dependency_unlock_bonus}, "
          f"mandatory={policy.mandatory_bonus}")
    print(f"        rules: {policy.mandatory_rule} / {policy.priority_policy} / "
          f"{policy.tie_break_rule}")
    print()


def graph_report(dataset):
    """Build the dependency graph, check it and report mandatory closure.

    Args:
        dataset: The Dataset to check.
    """
    graph = DependencyGraph.from_dataset(dataset)
    print(f"Dependency graph ({dataset.label}): {len(graph.task_ids)} tasks, "
          f"{graph.edge_count} edges")
    try:
        order = graph.topological_order()
    except CycleError as error:
        print(f"  INVALID: {error}")
        return
    print("  Acyclic: yes. Example topological order (first 8): "
          + ", ".join(order[:8]))

    mandatory = dataset.mandatory_ids
    if not mandatory:
        print()
        return
    policy = dataset.policy
    closure = graph.closure(mandatory)
    hours = total_duration(dataset.tasks, closure)
    print(f"  Mandatory tasks plus all prerequisites: {len(closure)} tasks, {hours} hours")
    print(f"  Policy limits: {policy.max_tasks} tasks, {policy.available_hours} hours")
    for task_id in mandatory:
        needs = sorted(graph.prerequisites(task_id))
        print(f"    {task_id} needs: {', '.join(needs) if needs else 'nothing'}")
    if len(closure) > policy.max_tasks or hours > policy.available_hours:
        print("  WARNING: the mandatory tasks cannot all fit within the policy limits")
    print()


def score_report(dataset):
    """Compute adjusted scores, print the top tasks and save the full table.

    Args:
        dataset: The Dataset to score.
    """
    graph = DependencyGraph.from_dataset(dataset)
    scores = compute_adjusted_scores(dataset, graph)
    ranking = rank_tasks(dataset, scores)
    lowest = min(s.total for s in scores.values())
    print(f"Adjusted scores ({dataset.label}): {len(scores)} tasks, "
          f"lowest score {lowest:.2f}")
    print("  Top 10 by score per hour:")
    print("  task   hours  unlocks  adjusted  per_hour")
    for task_id in ranking[:10]:
        task, s = dataset.tasks[task_id], scores[task_id]
        print(f"  {task_id:<6} {task.duration:>5}  {s.unlock_count:>7}  "
              f"{s.total:>8.2f}  {s.total / task.duration:>8.2f}")
    path = OUTPUT_DIR / f"adjusted_scores_{dataset.student_id}.csv"
    write_scores_csv(path, dataset, scores)
    print(f"  Full score table saved to {path.name} in the outputs folder")
    print()


def mandatory_report(dataset):
    """Analyse the mandatory tasks and print the outcome.

    Args:
        dataset: The Dataset to analyse.
    """
    graph = DependencyGraph.from_dataset(dataset)
    scores = compute_adjusted_scores(dataset, graph)
    print(f"Mandatory handling ({dataset.label}):")
    try:
        analysis = analyse_mandatory(dataset, graph, scores)
    except CycleError as error:
        print(f"  INVALID: {error}")
        print()
        return
    for line in analysis.messages:
        print(f"  {line}")
    print()


def greedy_report(dataset):
    """Run the greedy baseline and print its result.

    Args:
        dataset: The Dataset to run on.
    """
    graph = DependencyGraph.from_dataset(dataset)
    scores = compute_adjusted_scores(dataset, graph)
    print(f"Greedy baseline ({dataset.label}):")
    try:
        result = greedy_strategy(dataset, graph, scores)
    except CycleError as error:
        print(f"  INVALID: {error}")
        print()
        return
    for line in describe_result(result, dataset.policy):
        print(f"  {line}")
    print()


def backtracking_report(dataset):
    """Run backtracking, print its result and compare it with greedy.

    Args:
        dataset: The Dataset to run on.
    """
    graph = DependencyGraph.from_dataset(dataset)
    scores = compute_adjusted_scores(dataset, graph)
    print(f"Backtracking ({dataset.label}):")
    try:
        result = backtracking_strategy(dataset, graph, scores)
        greedy = greedy_strategy(dataset, graph, scores)
    except CycleError as error:
        print(f"  INVALID: {error}")
        print()
        return
    for line in describe_result(result, dataset.policy):
        print(f"  {line}")
    gain = result.total_score - greedy.total_score
    print(f"  Comparison with greedy: {greedy.total_score:.2f} -> "
          f"{result.total_score:.2f} ({gain:+.2f}, {gain / greedy.total_score:+.1%})")
    print()


def schedule_report(dataset):
    """Build schedules for both strategies, save the files, print the final one.

    Args:
        dataset: The Dataset to run on.
    """
    graph = DependencyGraph.from_dataset(dataset)
    scores = compute_adjusted_scores(dataset, graph)
    print(f"Schedules and output files ({dataset.label}):")
    try:
        results = [greedy_strategy(dataset, graph, scores),
                   backtracking_strategy(dataset, graph, scores)]
        schedules = [build_schedule(dataset, graph, r.selected_ids) for r in results]
    except CycleError as error:
        print(f"  INVALID: {error}")
        print()
        return
    for result, schedule in zip(results, schedules):
        paths = write_outputs(dataset, graph, scores, result, schedule, OUTPUT_DIR)
        status = "VALID" if schedule.valid else "INVALID"
        print(f"  {result.strategy}: schedule {status}, {schedule.late_count} of "
              f"{len(schedule.items)} tasks finish after their deadline")
        print(f"    saved: {', '.join(p.name for p in paths)}")

    final = schedules[-1]
    print("  Final schedule (backtracking result):")
    print("  pos  task   start  finish  deadline  status")
    for item in final.items:
        late = item.finish - item.deadline
        status = "on time" if item.on_time else f"late by {late}"
        print(f"  {item.position:>3}  {item.task_id:<6} {item.start:>5}  "
              f"{item.finish:>6}  {item.deadline:>8}  {status}")
    print()


def main(argv=None):
    """Load the main and greedy-failure datasets and summarise them.

    Args:
        argv: Optional argument list (defaults to sys.argv[1:]).

    Returns:
        0 on success, 1 if the data could not be loaded.
    """
    parser = argparse.ArgumentParser(description="WM189 task scheduling coursework")
    parser.add_argument("student_id", help="student ID the CSVs were generated for")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR),
                        help="folder containing the generated CSVs (default: ./data)")
    args = parser.parse_args(argv)

    try:
        main_data = load_dataset(args.data_dir, args.student_id)
        gf_data = load_dataset(args.data_dir, args.student_id, greedy_failure=True)
    except DataError as error:
        print(f"Data error: {error}", file=sys.stderr)
        return 1

    summarise(main_data)
    graph_report(main_data)
    score_report(main_data)
    mandatory_report(main_data)
    greedy_report(main_data)
    backtracking_report(main_data)
    schedule_report(main_data)
    summarise(gf_data)
    graph_report(gf_data)
    return 0


if __name__ == "__main__":
    sys.exit(main())