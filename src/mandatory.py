"""Mandatory task handling shared by every strategy.

Applies the policy rule must_include_if_feasible: finds the most mandatory
tasks (with their prerequisites) that fit within the limits, ranks the best
combinations by total adjusted score, and explains any mandatory task left out.
"""

from dataclasses import dataclass
from itertools import combinations
from src.graph import CycleError, total_duration

SUPPORTED_RULE = "must_include_if_feasible"
MAX_MANDATORY_FOR_SUBSET_SEARCH = 20


@dataclass(frozen=True)
class SubsetOption:
    """One combination of mandatory tasks, with its prerequisites.

    Args:
        mandatory_ids: The mandatory tasks in this combination.
        closure_ids: Those tasks plus every prerequisite they need.
        task_count: Number of tasks in the closure.
        hours: Total duration of the closure.
        score: Total adjusted score of the closure.
    """

    mandatory_ids: tuple
    closure_ids: frozenset
    task_count: int
    hours: int
    score: float


@dataclass(frozen=True)
class MandatoryAnalysis:
    """The result of analysing a dataset's mandatory tasks.

    Args:
        mandatory_ids: All mandatory task IDs, in file order.
        all_fit: True if every mandatory task fits together.
        required_count: Most mandatory tasks that can be included together.
        full_task_count: Tasks needed to include every mandatory task.
        full_hours: Hours needed to include every mandatory task.
        options_at_max: Every feasible combination with required_count
            mandatory tasks, best first.
        best_option: The top-ranked combination (None if no mandatory tasks).
        messages: Human-readable lines describing the outcome.
    """

    mandatory_ids: tuple
    all_fit: bool
    required_count: int
    full_task_count: int
    full_hours: int
    options_at_max: tuple
    best_option: SubsetOption
    messages: tuple

    @property
    def forced_ids(self):
        """Return the recommended starting set (mandatory plus prerequisites)."""
        if self.best_option is None:
            return frozenset()
        return self.best_option.closure_ids


@dataclass(frozen=True)
class ExclusionNote:
    """Why a mandatory task is missing from a selection.

    Args:
        task_id: The mandatory task that was left out.
        reason: Plain-English explanation.
        justified: True if adding it really would break a limit.
    """

    task_id: str
    reason: str
    justified: bool


def _fits(policy, task_count, hours):
    """Check a task count and hour total against the policy limits.

    Args:
        policy: The Policy.
        task_count: Number of tasks.
        hours: Total hours.

    Returns:
        True if both limits are respected.
    """
    return task_count <= policy.max_tasks and hours <= policy.available_hours


def analyse_mandatory(dataset, graph, scores):
    """Decide how many mandatory tasks can be included and which combinations.

    Args:
        dataset: The loaded Dataset.
        graph: The DependencyGraph for the dataset.
        scores: Mapping of task_id to ScoreBreakdown.

    Returns:
        A MandatoryAnalysis.

    Raises:
        ValueError: If the policy rule is unsupported or there are too many
            mandatory tasks for the exhaustive combination search.
        CycleError: If the dependency graph contains a cycle.
    """
    policy = dataset.policy
    if policy.mandatory_rule != SUPPORTED_RULE:
        raise ValueError(f"Unsupported mandatory_rule: {policy.mandatory_rule!r}")
    cycle = graph.find_cycle()
    if cycle:
        raise CycleError(cycle)

    mandatory = tuple(dataset.mandatory_ids)
    if len(mandatory) > MAX_MANDATORY_FOR_SUBSET_SEARCH:
        raise ValueError(
            f"{len(mandatory)} mandatory tasks is too many for the exhaustive "
            f"combination search (limit {MAX_MANDATORY_FOR_SUBSET_SEARCH})"
        )
    if not mandatory:
        return MandatoryAnalysis((), True, 0, 0, 0, (), None,
                                 ("No mandatory tasks in this dataset.",))

    single = {t: frozenset(graph.closure([t])) for t in mandatory}
    full = frozenset().union(*single.values())
    full_hours = total_duration(dataset.tasks, full)

    feasible = []
    for size in range(len(mandatory) + 1):
        for subset in combinations(mandatory, size):
            closure = frozenset().union(*(single[t] for t in subset))
            hours = total_duration(dataset.tasks, closure)
            if _fits(policy, len(closure), hours):
                score = sum(scores[t].total for t in closure)
                feasible.append(SubsetOption(subset, closure, len(closure), hours, score))

    required = max(len(o.mandatory_ids) for o in feasible)
    at_max = sorted(
        (o for o in feasible if len(o.mandatory_ids) == required),
        key=lambda o: (-round(o.score, 9), o.mandatory_ids),
    )
    all_fit = required == len(mandatory)

    messages = []
    for task_id in mandatory:
        alone = single[task_id]
        hours = total_duration(dataset.tasks, alone)
        if not _fits(policy, len(alone), hours):
            messages.append(
                f"{task_id} cannot be included even on its own: it and its "
                f"prerequisites need {len(alone)} tasks and {hours} hours."
            )
    if all_fit:
        messages.append(
            f"All {len(mandatory)} mandatory tasks and their prerequisites fit: "
            f"{len(full)} tasks, {full_hours} hours."
        )
    else:
        messages.append(
            f"WARNING: the {len(mandatory)} mandatory tasks plus all prerequisites "
            f"need {len(full)} tasks and {full_hours} hours, but the policy allows "
            f"{policy.max_tasks} tasks and {policy.available_hours} hours."
        )
        messages.append(
            f"At most {required} of {len(mandatory)} mandatory tasks can be "
            f"included together ({len(at_max)} combination(s) reach this)."
        )
        for rank, option in enumerate(at_max, start=1):
            messages.append(
                f"  {rank}. {', '.join(option.mandatory_ids)}: {option.task_count} "
                f"tasks, {option.hours} hours, total score {option.score:.2f}"
            )
    best = at_max[0]
    messages.append(
        f"Recommended starting set: {', '.join(best.mandatory_ids)} "
        f"(highest total adjusted score among the best combinations)."
    )
    return MandatoryAnalysis(mandatory, all_fit, required, len(full), full_hours,
                             tuple(at_max), best, tuple(messages))


def count_selected_mandatory(dataset, selected_ids):
    """Count how many mandatory tasks a selection includes.

    Args:
        dataset: The loaded Dataset.
        selected_ids: Iterable of selected task IDs.

    Returns:
        The number of selected tasks that are mandatory.
    """
    chosen = set(selected_ids)
    return sum(1 for t in dataset.mandatory_ids if t in chosen)


def explain_mandatory_exclusions(dataset, graph, selected_ids):
    """Explain every mandatory task missing from a selection.

    Args:
        dataset: The loaded Dataset.
        graph: The DependencyGraph for the dataset.
        selected_ids: Iterable of selected task IDs.

    Returns:
        A list of ExclusionNote, one per missing mandatory task. A note is
        justified only if adding that task and its prerequisites to the
        selection would break available_hours or max_tasks.
    """
    policy = dataset.policy
    chosen = set(selected_ids)
    notes = []
    for task_id in dataset.mandatory_ids:
        if task_id in chosen:
            continue
        combined = chosen | graph.closure([task_id])
        hours = total_duration(dataset.tasks, combined)
        if _fits(policy, len(combined), hours):
            notes.append(ExclusionNote(
                task_id,
                f"{task_id} would still fit ({len(combined)} tasks, {hours} hours) "
                f"so leaving it out is NOT justified.",
                False,
            ))
        else:
            notes.append(ExclusionNote(
                task_id,
                f"adding {task_id} and its prerequisites would need {len(combined)} "
                f"tasks and {hours} hours, exceeding the limits of "
                f"{policy.max_tasks} tasks and {policy.available_hours} hours.",
                True,
            ))
    return notes