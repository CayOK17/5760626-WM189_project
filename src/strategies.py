"""Selection strategies. Each returns a results.SelectionResult.

Every strategy is a function taking (dataset, graph, scores) so that the
tests and the report can run any strategy through the same pipeline.
"""

import time

from src.graph import total_duration
from src.mandatory import analyse_mandatory
from src.results import evaluate_selection
from src.scoring import tie_break_key

OBJECTIVES = ("adjusted", "base_value")


def task_values(dataset, scores, objective="adjusted"):
    """Return the value each task contributes under an objective.

    Args:
        dataset: The loaded Dataset.
        scores: Mapping of task_id to ScoreBreakdown.
        objective: "adjusted" (the adjusted score) or "base_value" (the raw
            base_value, used for the greedy-failure comparison).

    Returns:
        A dict mapping task_id to a number.

    Raises:
        ValueError: If the objective is not supported.
    """
    if objective == "adjusted":
        return {t: scores[t].total for t in dataset.tasks}
    if objective == "base_value":
        return {t: float(task.base_value) for t, task in dataset.tasks.items()}
    raise ValueError(f"Unsupported objective: {objective!r}")


def rank_by_value_per_hour(dataset, values):
    """Rank tasks by value per hour, applying the policy tie-break rule.

    Args:
        dataset: The loaded Dataset.
        values: Mapping of task_id to the value being maximised.

    Returns:
        A list of task IDs, best first. Ties use the policy's tie_break_rule,
        then task_id so the order is stable.
    """
    rule = dataset.policy.tie_break_rule

    def sort_key(task_id):
        task = dataset.tasks[task_id]
        return (-round(values[task_id] / task.duration, 9),
                tie_break_key(rule, task), task_id)

    return sorted(dataset.tasks, key=sort_key)


def greedy_strategy(dataset, graph, scores, analysis=None, objective="adjusted"):
    """Greedy baseline: mandatory set first, then best value per hour.

    Args:
        dataset: The loaded Dataset.
        graph: The DependencyGraph for the dataset.
        scores: Mapping of task_id to ScoreBreakdown.
        analysis: Optional precomputed MandatoryAnalysis.
        objective: "adjusted" or "base_value".

    Returns:
        A SelectionResult.

    Raises:
        CycleError: If the dependency graph contains a cycle.
        ValueError: If the objective or a policy rule is unsupported.
    """
    started = time.perf_counter()
    values = task_values(dataset, scores, objective)
    if analysis is None:
        analysis = analyse_mandatory(dataset, graph, scores)
    policy = dataset.policy

    selected = set(analysis.forced_ids)
    hours_used = total_duration(dataset.tasks, selected)
    ranking = rank_by_value_per_hour(dataset, values)

    changed = True
    while changed:
        changed = False
        for task_id in ranking:
            if task_id in selected or values[task_id] <= 0:
                continue
            bundle = graph.closure([task_id]) - selected
            bundle_hours = total_duration(dataset.tasks, bundle)
            if (len(selected) + len(bundle) <= policy.max_tasks
                    and hours_used + bundle_hours <= policy.available_hours):
                selected |= bundle
                hours_used += bundle_hours
                changed = True

    return evaluate_selection(
        dataset, graph, scores, selected, "greedy", f"{objective} per hour",
        time.perf_counter() - started,
        required_mandatory=analysis.required_count, values=values,
    )