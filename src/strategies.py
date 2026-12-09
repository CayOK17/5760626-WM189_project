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


def backtracking_strategy(dataset, graph, scores, analysis=None,
                          objective="adjusted", max_nodes=None, trace=None):
    """Exact backtracking search with pruning over all tasks.

    Args:
        dataset: The loaded Dataset.
        graph: The DependencyGraph for the dataset.
        scores: Mapping of task_id to ScoreBreakdown.
        analysis: Optional precomputed MandatoryAnalysis.
        objective: "adjusted" or "base_value".
        max_nodes: Optional cap on nodes visited. If reached, the search
            stops and the result is not proven optimal.
        trace: Optional list; if given, each decision is appended to it as
            a text line (used for the algorithm trace).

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
    required = analysis.required_count

    ranking = rank_by_value_per_hour(dataset, values)
    rank_pos = {t: i for i, t in enumerate(ranking)}
    order = graph.topological_order(key=rank_pos.get)
    count_all = len(order)
    pos = {t: i for i, t in enumerate(order)}

    duration = [dataset.tasks[t].duration for t in order]
    value = [values[t] for t in order]
    is_mandatory = [dataset.tasks[t].mandatory for t in order]
    pred_mask = [0] * count_all
    anc_mask = [0] * count_all
    for t in order:
        for p in graph.predecessors(t):
            pred_mask[pos[t]] |= 1 << pos[p]
        for a in graph.prerequisites(t):
            anc_mask[pos[t]] |= 1 << pos[a]
    mandatory_positions = [i for i in range(count_all) if is_mandatory[i]]
    by_density = sorted((i for i in range(count_all) if value[i] > 0),
                        key=lambda i: -value[i] / duration[i])
    by_value = sorted((i for i in range(count_all) if value[i] > 0),
                      key=lambda i: -value[i])

    best = {"value": float("-inf"), "mask": None}
    stats = {"nodes": 0, "bound": 0, "mandatory": 0, "infeasible": 0,
             "improvements": 0, "stopped": False}
    epsilon = 1e-9

    def log(depth, text):
        if trace is not None:
            trace.append("  " * depth + text)

    def optimistic(i, hours_left, slots_left, skipped):
        """Upper bound on extra value from tasks i onwards (ignores deps)."""
        by_hours = 0.0
        room = hours_left
        for j in by_density:
            if j < i or anc_mask[j] & skipped:
                continue
            if duration[j] <= room:
                by_hours += value[j]
                room -= duration[j]
            else:
                by_hours += value[j] * room / duration[j]
                break
        by_slots = 0.0
        taken = 0
        for j in by_value:
            if taken == slots_left:
                break
            if j < i or anc_mask[j] & skipped or duration[j] > hours_left:
                continue
            by_slots += value[j]
            taken += 1
        return min(by_hours, by_slots)

    def search(i, hours, count, total, included, skipped, mandatory_count, depth):
        if stats["stopped"]:
            return
        stats["nodes"] += 1
        if max_nodes is not None and stats["nodes"] > max_nodes:
            stats["stopped"] = True
            return
        if i == count_all:
            if mandatory_count >= required and total > best["value"] + epsilon:
                best["value"], best["mask"] = total, included
                stats["improvements"] += 1
                log(depth, f"leaf: value {total:.2f} -> NEW BEST")
            else:
                log(depth, f"leaf: value {total:.2f} -> not better")
            return
        task_id = order[i]
        log(depth, f"decide {task_id}: hours {hours}/{policy.available_hours}, "
                   f"tasks {count}/{policy.max_tasks}, value {total:.2f}")

        reachable = mandatory_count + sum(
            1 for j in mandatory_positions if j >= i and not anc_mask[j] & skipped)
        if reachable < required:
            stats["mandatory"] += 1
            log(depth, f"PRUNE mandatory: only {reachable} mandatory reachable, "
                       f"{required} needed")
            return
        bound = total + optimistic(i, policy.available_hours - hours,
                                   policy.max_tasks - count, skipped)
        if bound <= best["value"] + epsilon:
            stats["bound"] += 1
            log(depth, f"PRUNE bound: best possible {bound:.2f} <= best {best['value']:.2f}")
            return

        bit = 1 << i
        if pred_mask[i] & included != pred_mask[i]:
            stats["infeasible"] += 1
            log(depth, f"cannot include {task_id}: a prerequisite was skipped")
        elif hours + duration[i] > policy.available_hours:
            stats["infeasible"] += 1
            log(depth, f"cannot include {task_id}: would exceed available_hours")
        elif count + 1 > policy.max_tasks:
            stats["infeasible"] += 1
            log(depth, f"cannot include {task_id}: would exceed max_tasks")
        else:
            log(depth, f"include {task_id}")
            search(i + 1, hours + duration[i], count + 1, total + value[i],
                   included | bit, skipped, mandatory_count + is_mandatory[i],
                   depth + 1)
        log(depth, f"skip {task_id}")
        search(i + 1, hours, count, total, included, skipped | bit,
               mandatory_count, depth + 1)

    search(0, 0, 0, 0.0, 0, 0, 0, 0)

    mask = best["mask"] or 0
    selected = {order[i] for i in range(count_all) if mask >> i & 1}
    details = {
        "Search space": f"all {count_all} tasks (no candidate subset)",
        "Nodes visited": stats["nodes"],
        "Pruned by bound": stats["bound"],
        "Pruned by mandatory count": stats["mandatory"],
        "Include branches infeasible": stats["infeasible"],
        "Improvements found": stats["improvements"],
        "Proven optimal": "no (node limit reached)" if stats["stopped"] else "yes",
    }
    return evaluate_selection(
        dataset, graph, scores, selected, "backtracking",
        f"{objective} (exact search)", time.perf_counter() - started,
        required_mandatory=required, values=values, details=details,
    )