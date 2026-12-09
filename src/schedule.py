"""Schedule building and output files.

Orders a selection by effective deadline (earliest deadline first, respecting
dependencies), computes start and finish hours, and writes the schedule,
rejected and summary files. Late finishes are reported, not treated as errors,
because deadlines are only a score bonus in the policy.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

from src.scoring import tie_break_key


@dataclass(frozen=True)
class ScheduleItem:
    """One task's place in the final schedule.

    Args:
        position: 1-based position in the order.
        task_id: The task.
        start: Hour at which the task starts.
        finish: Hour at which the task finishes.
        deadline: The task's own deadline.
        effective_deadline: Deadline tightened by its dependents.
        on_time: True if finish is not after the task's own deadline.
    """

    position: int
    task_id: str
    start: int
    finish: int
    deadline: int
    effective_deadline: int
    on_time: bool


@dataclass(frozen=True)
class Schedule:
    """An ordered schedule with its validity problems.

    Args:
        items: ScheduleItems in running order.
        problems: Descriptions of any dependency or limit problems.
    """

    items: tuple
    problems: tuple

    @property
    def valid(self):
        """Return True if the order respects dependencies and the limits."""
        return not self.problems

    @property
    def order(self):
        """Return the task IDs in running order."""
        return [item.task_id for item in self.items]

    @property
    def total_hours(self):
        """Return the finish time of the last task."""
        return self.items[-1].finish if self.items else 0

    @property
    def late_count(self):
        """Return how many tasks finish after their own deadline."""
        return sum(1 for item in self.items if not item.on_time)

    @property
    def max_lateness(self):
        """Return the largest number of hours any task finishes late."""
        return max([i.finish - i.deadline for i in self.items] + [0])


def effective_deadlines(dataset, graph, selected):
    """Tighten each selected task's deadline using its selected dependents.

    Args:
        dataset: The loaded Dataset.
        graph: The DependencyGraph for the dataset.
        selected: Set of selected task IDs.

    Returns:
        A dict mapping task_id to its effective deadline.

    Raises:
        CycleError: If the selected tasks contain a dependency cycle.
    """
    effective = {}
    for task_id in reversed(graph.topological_order(nodes=selected)):
        value = dataset.tasks[task_id].deadline
        for succ in graph.successors(task_id):
            if succ in selected:
                value = min(value, effective[succ] - dataset.tasks[succ].duration)
        effective[task_id] = value
    return effective


def build_schedule(dataset, graph, selected_ids):
    """Order a selection and compute start and finish times.

    Args:
        dataset: The loaded Dataset.
        graph: The DependencyGraph for the dataset.
        selected_ids: Iterable of selected task IDs.

    Returns:
        A Schedule. Its problems list is empty if the order respects every
        dependency and the policy limits.

    Raises:
        CycleError: If the selected tasks contain a dependency cycle.
    """
    selected = set(selected_ids)
    policy = dataset.policy
    effective = effective_deadlines(dataset, graph, selected)
    rule = policy.tie_break_rule

    def key(task_id):
        return (effective[task_id], tie_break_key(rule, dataset.tasks[task_id]))

    order = graph.topological_order(nodes=selected, key=key)
    items = []
    clock = 0
    for position, task_id in enumerate(order, start=1):
        task = dataset.tasks[task_id]
        finish = clock + task.duration
        items.append(ScheduleItem(position, task_id, clock, finish, task.deadline,
                                  effective[task_id], finish <= task.deadline))
        clock = finish

    problems = graph.validate_selection(selected, order)
    if clock > policy.available_hours:
        problems.append(
            f"Schedule length {clock} exceeds available_hours {policy.available_hours}")
    if len(order) > policy.max_tasks:
        problems.append(f"{len(order)} tasks exceeds max_tasks {policy.max_tasks}")
    return Schedule(tuple(items), tuple(problems))


def selection_reason(dataset, graph, selected, scores, task_id):
    """Explain why a task is in the selection.

    Args:
        dataset: The loaded Dataset.
        graph: The DependencyGraph for the dataset.
        selected: Set of selected task IDs.
        scores: Mapping of task_id to ScoreBreakdown.
        task_id: The selected task.

    Returns:
        A short plain-English reason.
    """
    parts = []
    if dataset.tasks[task_id].mandatory:
        parts.append("mandatory task")
    needed_by = sorted(s for s in graph.successors(task_id) if s in selected)
    if needed_by:
        parts.append(f"prerequisite of {', '.join(needed_by)}")
    parts.append(f"adjusted score {scores[task_id].total:.2f}")
    return "; ".join(parts)


def summary_lines(result, schedule, policy):
    """Format the result and schedule as printable lines.

    Args:
        result: The SelectionResult.
        schedule: The Schedule built from it.
        policy: The Policy used.

    Returns:
        A list of text lines.
    """
    from src.results import describe_result

    lines = describe_result(result, policy)
    lines.append(f"Schedule order: {' -> '.join(schedule.order)}")
    lines.append(f"Schedule length: {schedule.total_hours} hours "
                 f"(limit {policy.available_hours})")
    lines.append(f"Schedule validity: {'VALID' if schedule.valid else 'INVALID'}")
    lines.extend(f"  Problem: {p}" for p in schedule.problems)
    lines.append(f"Deadlines: {schedule.late_count} of {len(schedule.items)} tasks "
                 f"finish after their own deadline (largest lateness "
                 f"{schedule.max_lateness} hours; deadlines are a score bonus, "
                 f"not a hard constraint)")
    return lines


def write_outputs(dataset, graph, scores, result, schedule, output_dir):
    """Write the selected, rejected and summary files for one strategy.

    Args:
        dataset: The loaded Dataset.
        graph: The DependencyGraph for the dataset.
        scores: Mapping of task_id to ScoreBreakdown.
        result: The SelectionResult.
        schedule: The Schedule built from the result.
        output_dir: Folder to write into (created if missing).

    Returns:
        A list of the Paths written.
    """
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    tag = f"{result.strategy}_{dataset.student_id}"
    selected = set(result.selected_ids)

    schedule_path = folder / f"schedule_{tag}.csv"
    with schedule_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "position", "task_id", "task_name", "task_type", "mandatory",
            "start_hour", "duration", "finish_hour", "deadline",
            "effective_deadline", "on_time", "prerequisites", "adjusted_score",
            "base_value", "reason",
        ])
        for item in schedule.items:
            task = dataset.tasks[item.task_id]
            writer.writerow([
                item.position, item.task_id, task.task_name, task.task_type,
                "yes" if task.mandatory else "no", item.start, task.duration,
                item.finish, item.deadline, item.effective_deadline,
                "yes" if item.on_time else "no",
                ";".join(graph.predecessors(item.task_id)),
                f"{scores[item.task_id].total:.3f}", task.base_value,
                selection_reason(dataset, graph, selected, scores, item.task_id),
            ])

    rejected_path = folder / f"rejected_{tag}.csv"
    with rejected_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "task_id", "task_name", "task_type", "mandatory", "duration",
            "base_value", "adjusted_score", "reason",
        ])
        for task_id, reason in result.rejected.items():
            task = dataset.tasks[task_id]
            writer.writerow([
                task_id, task.task_name, task.task_type,
                "yes" if task.mandatory else "no", task.duration,
                task.base_value, f"{scores[task_id].total:.3f}", reason,
            ])

    summary_path = folder / f"summary_{tag}.txt"
    lines = summary_lines(result, schedule, dataset.policy)
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [schedule_path, rejected_path, summary_path]