"""Common result format shared by every strategy.

Every strategy returns a SelectionResult built by evaluate_selection, so
validity checking, totals and rejection reasons are written once and
applied identically to all strategies.
"""

from dataclasses import dataclass, field

from src.graph import total_duration
from src.mandatory import count_selected_mandatory, explain_mandatory_exclusions


@dataclass(frozen=True)
class SelectionResult:
    """The outcome of one strategy on one dataset.

    Args:
        strategy: Name of the strategy, e.g. "greedy".
        objective: What the strategy tried to maximise.
        selected_ids: Selected task IDs, in task file order.
        rejected: Mapping of every unselected task_id to a reason.
        task_count: Number of selected tasks.
        total_hours: Total duration of the selected tasks.
        total_score: Total adjusted score of the selected tasks.
        total_value: Total base_value of the selected tasks.
        mandatory_selected: How many mandatory tasks were selected.
        mandatory_total: How many mandatory tasks exist.
        mandatory_notes: ExclusionNote for each mandatory task left out.
        valid: True if no problems were found.
        problems: Descriptions of every problem found (empty if valid).
        runtime_seconds: Time the strategy took.
        details: Extra strategy-specific facts (for example nodes visited).
    """

    strategy: str
    objective: str
    selected_ids: tuple
    rejected: dict
    task_count: int
    total_hours: int
    total_score: float
    total_value: int
    mandatory_selected: int
    mandatory_total: int
    mandatory_notes: tuple
    valid: bool
    problems: tuple
    runtime_seconds: float
    details: dict = field(default_factory=dict)


def rejection_reason(dataset, graph, selected_ids, task_id, values=None):
    """Explain why a task is not in a selection.

    Args:
        dataset: The loaded Dataset.
        graph: The DependencyGraph for the dataset.
        selected_ids: The final selection.
        task_id: The unselected task to explain.
        values: Optional mapping of task_id to the value the strategy
            maximised, used to explain non-positive values.

    Returns:
        A plain-English reason.
    """
    policy = dataset.policy
    chosen = set(selected_ids)
    hours_left = policy.available_hours - total_duration(dataset.tasks, chosen)
    slots_left = policy.max_tasks - len(chosen)
    bundle = graph.closure([task_id]) - chosen
    bundle_hours = total_duration(dataset.tasks, bundle)
    if len(bundle) > slots_left or bundle_hours > hours_left:
        missing = sorted(bundle - {task_id})
        extra = ""
        if missing:
            extra = f" and its missing prerequisites ({', '.join(missing)})"
        return (f"adding it{extra} would need {bundle_hours} hours and "
                f"{len(bundle)} task slots, but only {hours_left} hours and "
                f"{slots_left} slots remain")
    if values is not None and values.get(task_id, 1) <= 0:
        return "its value is not positive, so it is never chosen on its own"
    return "it would still fit, but this strategy chose not to include it"


def evaluate_selection(dataset, graph, scores, selected_ids, strategy, objective,
                       runtime_seconds, required_mandatory=None, values=None,
                       details=None):
    """Check a selection and package it as a SelectionResult.

    The selection is checked against dependency closure, available_hours,
    max_tasks and the mandatory rule, so an invalid selection is reported
    and never passed off as valid.

    Args:
        dataset: The loaded Dataset.
        graph: The DependencyGraph for the dataset.
        scores: Mapping of task_id to ScoreBreakdown.
        selected_ids: Iterable of selected task IDs.
        strategy: Name of the strategy.
        objective: What the strategy maximised.
        runtime_seconds: Time the strategy took.
        required_mandatory: Optional number of mandatory tasks the selection
            must reach (from the mandatory analysis).
        values: Optional mapping of task_id to the maximised value.
        details: Optional dict of extra strategy-specific facts.

    Returns:
        A SelectionResult.
    """
    policy = dataset.policy
    chosen = set(selected_ids)
    unknown = sorted(chosen - set(dataset.tasks))
    known = chosen - set(unknown)
    selected = tuple(t for t in dataset.tasks if t in known)

    hours = total_duration(dataset.tasks, selected)
    problems = [f"{t} is selected but is not a known task" for t in unknown]
    problems.extend(graph.validate_selection(known))
    if hours > policy.available_hours:
        problems.append(
            f"Total duration {hours} exceeds available_hours {policy.available_hours}")
    if len(selected) > policy.max_tasks:
        problems.append(
            f"{len(selected)} tasks selected exceeds max_tasks {policy.max_tasks}")

    notes = tuple(explain_mandatory_exclusions(dataset, graph, known))
    problems.extend(n.reason for n in notes if not n.justified)
    mandatory_selected = count_selected_mandatory(dataset, known)
    if required_mandatory is not None and mandatory_selected < required_mandatory:
        problems.append(
            f"Only {mandatory_selected} mandatory tasks selected, but "
            f"{required_mandatory} can be included together")

    rejected = {
        t: rejection_reason(dataset, graph, known, t, values)
        for t in dataset.tasks if t not in known
    }
    return SelectionResult(
        strategy=strategy,
        objective=objective,
        selected_ids=selected,
        rejected=rejected,
        task_count=len(selected),
        total_hours=hours,
        total_score=sum(scores[t].total for t in selected),
        total_value=sum(dataset.tasks[t].base_value for t in selected),
        mandatory_selected=mandatory_selected,
        mandatory_total=len(dataset.mandatory_ids),
        mandatory_notes=notes,
        valid=not problems,
        problems=tuple(problems),
        runtime_seconds=runtime_seconds,
        details=dict(details or {}),
    )


def describe_result(result, policy):
    """Format a SelectionResult as printable lines.

    Args:
        result: The SelectionResult to describe.
        policy: The Policy used (for showing the limits).

    Returns:
        A list of text lines.
    """
    lines = [
        f"Strategy: {result.strategy} (objective: {result.objective})",
        f"Selected ({result.task_count}): {', '.join(result.selected_ids)}",
        f"Total: {result.task_count} tasks (limit {policy.max_tasks}), "
        f"{result.total_hours} hours (limit {policy.available_hours}), "
        f"adjusted score {result.total_score:.2f}, base value {result.total_value}",
        f"Mandatory tasks selected: {result.mandatory_selected} of "
        f"{result.mandatory_total}",
    ]
    for note in result.mandatory_notes:
        lines.append(f"  Mandatory {note.task_id} left out: {note.reason}")
    for key, value in result.details.items():
        lines.append(f"{key}: {value}")
    if result.valid:
        lines.append("Validity: VALID")
    else:
        lines.append("Validity: INVALID")
        lines.extend(f"  Problem: {p}" for p in result.problems)
    lines.append(f"Rejected tasks: {len(result.rejected)}")
    lines.append(f"Runtime: {result.runtime_seconds * 1000:.2f} ms")
    return lines