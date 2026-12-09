"""The five required tests, run end to end with their outputs saved.

Run from the project root with:  python -m src.experiments 5760626

Each test builds a scenario, runs the strategies, checks what it expects and
writes a report to the outputs folder. Strategies are also timed over
repeated runs and checked for reproducibility.
"""

import argparse
import statistics
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from src.graph import CycleError, DependencyGraph
from src.loader import load_dataset
from src.results import describe_result, evaluate_selection
from src.schedule import build_schedule, write_outputs
from src.scoring import compute_adjusted_scores
from src.strategies import backtracking_strategy, greedy_strategy

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
STRATEGIES = (greedy_strategy, backtracking_strategy)


@dataclass(frozen=True)
class Check:
    """One expectation and what actually happened.

    Args:
        description: What was expected.
        observed: What was seen.
        passed: True if the expectation held.
    """

    description: str
    observed: str
    passed: bool


@dataclass(frozen=True)
class TestOutcome:
    """The outcome of one required test.

    Args:
        number: Test number, 1 to 5.
        title: Short name of the test.
        checks: The Checks made.
        report_path: The report file written.
    """

    number: int
    title: str
    checks: tuple
    report_path: Path

    @property
    def passed(self):
        """Return True if every check passed."""
        return all(check.passed for check in self.checks)


def time_runs(function, repeats):
    """Time a function over repeated runs.

    Args:
        function: A function taking no arguments.
        repeats: How many times to run it.

    Returns:
        A dict with the mean, median, minimum and maximum time in milliseconds.
    """
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append((time.perf_counter() - start) * 1000)
    return {"mean": statistics.mean(times), "median": statistics.median(times),
            "min": min(times), "max": max(times), "runs": repeats}


def timing_line(name, timing):
    """Format a timing dict as one line.

    Args:
        name: Strategy name.
        timing: The dict from time_runs.

    Returns:
        A text line.
    """
    return (f"  {name}: mean {timing['mean']:.2f} ms, median {timing['median']:.2f} ms, "
            f"min {timing['min']:.2f} ms, max {timing['max']:.2f} ms "
            f"over {timing['runs']} runs")


def with_policy(dataset, **changes):
    """Return a copy of a dataset with some policy fields replaced.

    Args:
        dataset: The Dataset to copy.
        **changes: Policy fields to override.

    Returns:
        A new Dataset. The original is not changed.
    """
    return replace(dataset, policy=replace(dataset.policy, **changes))


def reproducible(function):
    """Run a strategy twice and compare the selections and scores.

    Args:
        function: A strategy function taking no arguments.

    Returns:
        True if both runs selected the same tasks with the same score.
    """
    first, second = function(), function()
    return (first.selected_ids == second.selected_ids
            and abs(first.total_score - second.total_score) < 1e-9)


def run_strategies(dataset, graph, scores, objective="adjusted", repeats=20):
    """Run both strategies, build schedules, time and reproducibility-check them.

    Args:
        dataset: The Dataset to run on.
        graph: Its DependencyGraph.
        scores: Its adjusted scores.
        objective: "adjusted" or "base_value".
        repeats: How many timed runs per strategy.

    Returns:
        A dict mapping strategy name to a dict with keys result, schedule,
        timing and reproducible.
    """
    runs = {}
    for strategy in STRATEGIES:
        def call(strategy=strategy):
            return strategy(dataset, graph, scores, objective=objective)
        result = call()
        runs[result.strategy] = {
            "result": result,
            "schedule": build_schedule(dataset, graph, result.selected_ids),
            "timing": time_runs(call, repeats),
            "reproducible": reproducible(call),
        }
    return runs


def run_lines(runs, policy):
    """Format the strategy runs as report lines.

    Args:
        runs: The dict from run_strategies.
        policy: The Policy used.

    Returns:
        A list of text lines.
    """
    lines = []
    for name, run in runs.items():
        lines.append(f"[{name}]")
        lines.extend(describe_result(run["result"], policy))
        lines.append(f"Schedule order: {' -> '.join(run['schedule'].order)}")
        lines.append(f"Schedule validity: "
                     f"{'VALID' if run['schedule'].valid else 'INVALID'}; "
                     f"{run['schedule'].late_count} of {len(run['schedule'].items)} "
                     f"tasks finish after their deadline")
        lines.append(f"Reproducible (two runs identical): "
                     f"{'yes' if run['reproducible'] else 'NO'}")
        lines.append("")
    lines.append("Timing (repeated runs, selection only):")
    lines.extend(timing_line(name, run["timing"]) for name, run in runs.items())
    return lines


def write_report(output_dir, number, slug, title, scenario, lines, checks, student_id):
    """Write one test report.

    Args:
        output_dir: Folder to write into.
        number: Test number.
        slug: Short file-name word for the test.
        title: Test title.
        scenario: Lines describing the scenario.
        lines: Result lines to include.
        checks: The Checks made.
        student_id: Student ID for the file name.

    Returns:
        The Path written.
    """
    path = Path(output_dir) / f"test{number}_{slug}_{student_id}.txt"
    text = [f"Test {number}: {title}", "=" * 60, "", "Scenario:"]
    text.extend(f"  {line}" for line in scenario)
    text.append("")
    text.extend(lines)
    text.append("")
    text.append("Checks:")
    for check in checks:
        text.append(f"  [{'PASS' if check.passed else 'FAIL'}] {check.description}")
        text.append(f"         observed: {check.observed}")
    text.append("")
    text.append(f"Overall: {'PASS' if all(c.passed for c in checks) else 'FAIL'}")
    path.write_text("\n".join(text) + "\n", encoding="utf-8")
    return path


def save_schedules(dataset, graph, scores, runs, output_dir, number, slug):
    """Write the schedule, rejected and summary files for each strategy.

    Args:
        dataset: The Dataset used.
        graph: Its DependencyGraph.
        scores: Its adjusted scores.
        runs: The dict from run_strategies.
        output_dir: The outputs folder.
        number: Test number.
        slug: Short file-name word.
    """
    folder = Path(output_dir) / f"test{number}_{slug}"
    for run in runs.values():
        write_outputs(dataset, graph, scores, run["result"], run["schedule"], folder)


def common_checks(runs):
    """Checks every successful test shares.

    Args:
        runs: The dict from run_strategies.

    Returns:
        A list of Checks.
    """
    checks = []
    for name, run in runs.items():
        checks.append(Check(f"{name} selection is valid",
                            "valid" if run["result"].valid else str(run["result"].problems),
                            run["result"].valid))
        checks.append(Check(f"{name} schedule respects every dependency and limit",
                            "valid" if run["schedule"].valid else str(run["schedule"].problems),
                            run["schedule"].valid))
        checks.append(Check(f"{name} is reproducible", str(run["reproducible"]),
                            run["reproducible"]))
    return checks


def position_check(runs, first, second):
    """Check that one task is scheduled before another in every strategy.

    Args:
        runs: The dict from run_strategies.
        first: Task that must come first.
        second: Task that must come later.

    Returns:
        A Check.
    """
    problems = []
    for name, run in runs.items():
        order = run["schedule"].order
        if first in order and second in order and order.index(first) > order.index(second):
            problems.append(f"{name} puts {second} before {first}")
    return Check(f"{first} is scheduled before {second} wherever both appear",
                 "; ".join(problems) or "order correct", not problems)


def test1_normal(dataset, graph, scores, output_dir, repeats):
    """Test 1: normal feasible case on the supplied policy."""
    runs = run_strategies(dataset, graph, scores, repeats=repeats)
    greedy, exact = runs["greedy"]["result"], runs["backtracking"]["result"]
    checks = common_checks(runs)
    checks.append(Check("backtracking is proven optimal", str(exact.details.get("Proven optimal")),
                        exact.details.get("Proven optimal") == "yes"))
    checks.append(Check("backtracking scores at least as high as greedy",
                        f"{exact.total_score:.2f} vs {greedy.total_score:.2f}",
                        exact.total_score >= greedy.total_score))
    checks.append(Check("both include at least 5 of 6 mandatory tasks",
                        f"greedy {greedy.mandatory_selected}, backtracking "
                        f"{exact.mandatory_selected}",
                        min(greedy.mandatory_selected, exact.mandatory_selected) >= 5))
    save_schedules(dataset, graph, scores, runs, output_dir, 1, "normal")
    scenario = [f"Supplied main data: {len(dataset.tasks)} tasks, "
                f"{len(dataset.dependencies)} dependencies.",
                f"Policy limits: {dataset.policy.available_hours} hours, "
                f"{dataset.policy.max_tasks} tasks, unchanged."]
    return write_report(output_dir, 1, "normal", "Normal feasible case", scenario,
                        run_lines(runs, dataset.policy), checks, dataset.student_id), checks


def test2_constrained(dataset, graph, scores, output_dir, repeats):
    """Test 2: resource-constrained case with 20 hours and 6 tasks."""
    tight = with_policy(dataset, available_hours=20, max_tasks=6)
    runs = run_strategies(tight, graph, scores, repeats=repeats)
    greedy, exact = runs["greedy"]["result"], runs["backtracking"]["result"]
    checks = common_checks(runs)
    for name, run in runs.items():
        result = run["result"]
        checks.append(Check(f"{name} stays within 20 hours and 6 tasks",
                            f"{result.total_hours} hours, {result.task_count} tasks",
                            result.total_hours <= 20 and result.task_count <= 6))
    checks.append(Check("backtracking scores at least as high as greedy",
                        f"{exact.total_score:.2f} vs {greedy.total_score:.2f}",
                        exact.total_score >= greedy.total_score))
    checks.append(Check("every unselected task has a recorded reason",
                        f"{len(exact.rejected)} rejected, "
                        f"{sum(1 for r in exact.rejected.values() if r)} with reasons",
                        all(exact.rejected.values())))
    save_schedules(tight, graph, scores, runs, output_dir, 2, "constrained")
    scenario = ["Supplied main data with the limits cut to 20 hours and 6 tasks",
                "(from 76 hours and 15 tasks), so most tasks must be rejected."]
    return write_report(output_dir, 2, "constrained", "Resource-constrained case",
                        scenario, run_lines(runs, tight.policy), checks,
                        dataset.student_id), checks


def test3_dependencies(dataset, graph, scores, output_dir, repeats):
    """Test 3: dependency-sensitive case, 30 hours and 8 tasks."""
    tight = with_policy(dataset, available_hours=30, max_tasks=8)
    runs = run_strategies(tight, graph, scores, repeats=repeats)

    ranked = sorted(dataset.tasks, key=lambda t: (-scores[t].total / dataset.tasks[t].duration, t))
    naive, hours = [], 0
    for task_id in ranked:
        task = dataset.tasks[task_id]
        if len(naive) < 8 and hours + task.duration <= 30:
            naive.append(task_id)
            hours += task.duration
    naive_result = evaluate_selection(tight, graph, scores, naive, "naive", "adjusted per hour", 0.0)

    checks = common_checks(runs)
    checks.append(Check("naive pick that ignores dependencies is detected as invalid",
                        "; ".join(naive_result.problems[:2]) or "no problems found",
                        not naive_result.valid))
    for name, run in runs.items():
        selected = set(run["result"].selected_ids)
        checks.append(Check(f"{name} brings T006's prerequisites (T004, T010, T041)",
                            f"selected {sorted(selected & {'T004', 'T010', 'T041', 'T006'})}",
                            "T006" not in selected or {"T004", "T010", "T041"} <= selected))
    checks.append(position_check(runs, "T041", "T004"))
    checks.append(position_check(runs, "T004", "T006"))
    checks.append(position_check(runs, "T010", "T006"))
    save_schedules(tight, graph, scores, runs, output_dir, 3, "dependencies")
    scenario = ["Supplied main data with the limits cut to 30 hours and 8 tasks.",
                "T006 is cheap and scores well but needs T004, T010 and T041 first,",
                "and T004 needs T041. A method that ignores dependencies is shown",
                f"for contrast: naive pick {', '.join(naive)} is "
                f"{'valid' if naive_result.valid else 'INVALID'}."]
    lines = ["[naive baseline, dependencies ignored]"]
    lines.extend(f"  Problem: {p}" for p in naive_result.problems)
    lines.append("")
    lines.extend(run_lines(runs, tight.policy))
    return write_report(output_dir, 3, "dependencies", "Dependency-sensitive case",
                        scenario, lines, checks, dataset.student_id), checks


def test4_cycle(dataset, graph, scores, output_dir, repeats):
    """Test 4: artificial cycle T001 -> T002 -> T003 -> T001 in a copy."""
    cycle_edges = [("T001", "T002"), ("T002", "T003"), ("T003", "T001")]
    broken = replace(dataset, dependencies=list(dataset.dependencies) + cycle_edges)
    bad_graph = DependencyGraph.from_dataset(broken)
    found = bad_graph.find_cycle()

    checks = [Check("original dataset has no cycle",
                    str(graph.find_cycle()), graph.find_cycle() is None),
              Check("test copy has 3 more edges than the original",
                    f"{len(broken.dependencies)} vs {len(dataset.dependencies)}",
                    len(broken.dependencies) == len(dataset.dependencies) + 3),
              Check("cycle is detected and returned",
                    " -> ".join(found) if found else "none", bool(found))]
    for label, action in (
            ("topological order", lambda: bad_graph.topological_order()),
            ("greedy strategy", lambda: greedy_strategy(broken, bad_graph, scores)),
            ("backtracking strategy", lambda: backtracking_strategy(broken, bad_graph, scores)),
            ("schedule building", lambda: build_schedule(broken, bad_graph, ["T001", "T002", "T003"]))):
        try:
            action()
            checks.append(Check(f"{label} refuses the cyclic graph", "no error raised", False))
        except CycleError as error:
            checks.append(Check(f"{label} refuses the cyclic graph",
                                f"CycleError: {error}", True))
    scenario = ["A copy of the main data with three extra dependencies added:",
                "T001 -> T002, T002 -> T003, T003 -> T001. The original files and",
                "the original dataset are not changed."]
    lines = ["Result: no schedule is produced for a cyclic graph; every stage",
             "stops with a CycleError that names the cycle."]
    return write_report(output_dir, 4, "cycle", "Artificial cycle", scenario, lines,
                        checks, dataset.student_id), checks


def test5_greedy_failure(data_dir, student_id, output_dir, repeats):
    """Test 5: greedy-failure file at 10 hours, objective base value."""
    small = with_policy(load_dataset(data_dir, student_id, greedy_failure=True),
                        available_hours=10)
    graph = DependencyGraph.from_dataset(small)
    scores = compute_adjusted_scores(small, graph)
    runs = run_strategies(small, graph, scores, objective="base_value", repeats=repeats)
    greedy, exact = runs["greedy"]["result"], runs["backtracking"]["result"]
    checks = common_checks(runs)
    checks.append(Check("greedy takes GF1 + GF2 with base value 19",
                        f"{', '.join(greedy.selected_ids)} = {greedy.total_value}",
                        set(greedy.selected_ids) == {"GF1", "GF2"} and greedy.total_value == 19))
    checks.append(Check("backtracking takes GF2 + GF3 with base value 20",
                        f"{', '.join(exact.selected_ids)} = {exact.total_value}",
                        set(exact.selected_ids) == {"GF2", "GF3"} and exact.total_value == 20))
    checks.append(Check("backtracking beats greedy", f"{exact.total_value} > {greedy.total_value}",
                        exact.total_value > greedy.total_value))
    save_schedules(small, graph, scores, runs, output_dir, 5, "greedy_failure")
    scenario = ["The 4-task greedy-failure file with the capacity set to 10 hours and",
                "the objective set to base value. GF1 has the best value per hour",
                "(9 in 4 h) so greedy takes it first, leaving only 6 hours, which fits",
                "GF2 but not GF3. The best choice is GF2 + GF3 (10 hours, value 20)."]
    return write_report(output_dir, 5, "greedy_failure", "Greedy failure case", scenario,
                        run_lines(runs, small.policy), checks, small.student_id), checks


def run_all(student_id, data_dir=DEFAULT_DATA_DIR, output_dir=OUTPUT_DIR, repeats=20):
    """Run the five required tests and save their reports.

    Args:
        student_id: The student ID in the data file names.
        data_dir: Folder holding the CSV files.
        output_dir: Folder to write the reports into.
        repeats: Timed runs per strategy per test.

    Returns:
        A list of five TestOutcomes.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(data_dir, student_id)
    graph = DependencyGraph.from_dataset(dataset)
    scores = compute_adjusted_scores(dataset, graph)
    titles = ["Normal feasible case", "Resource-constrained case",
              "Dependency-sensitive case", "Artificial cycle", "Greedy failure case"]
    jobs = [lambda: test1_normal(dataset, graph, scores, output_dir, repeats),
            lambda: test2_constrained(dataset, graph, scores, output_dir, repeats),
            lambda: test3_dependencies(dataset, graph, scores, output_dir, repeats),
            lambda: test4_cycle(dataset, graph, scores, output_dir, repeats),
            lambda: test5_greedy_failure(data_dir, student_id, output_dir, repeats)]
    outcomes = []
    for number, (title, job) in enumerate(zip(titles, jobs), start=1):
        path, checks = job()
        outcomes.append(TestOutcome(number, title, tuple(checks), path))
    return outcomes


def main(argv=None):
    """Run the five tests and print a pass/fail table."""
    parser = argparse.ArgumentParser(description="Run the five required tests.")
    parser.add_argument("student_id")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args(argv)
    outcomes = run_all(args.student_id, Path(args.data_dir), OUTPUT_DIR, args.repeats)
    print(f"Required tests (student {args.student_id}, {args.repeats} timed runs each):")
    for outcome in outcomes:
        passed = sum(c.passed for c in outcome.checks)
        print(f"  Test {outcome.number}: {outcome.title:<28} "
              f"{'PASS' if outcome.passed else 'FAIL'}  "
              f"({passed}/{len(outcome.checks)} checks)  -> {outcome.report_path.name}")
    return 0 if all(o.passed for o in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())