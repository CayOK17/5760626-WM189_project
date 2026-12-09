"""Adjusted task scoring driven entirely by the generated policy file.

Formula, for a task t:

    adjusted_score(t) =  base_value * weight_value
                       + deadline_bonus * weight_deadline
                       + mandatory_bonus (only if t is mandatory)
                       + dependency_unlock_bonus * direct_unlock_count
                       - difficulty * weight_difficulty
                       - risk_level * weight_risk

where deadline_bonus is the task's deadline normalised across the dataset
onto a 0 to 100 scale (earliest = 100, latest = 0), so it sits on
the same scale as base_value and the policy weights alone set how much
urgency matters relative to value.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

DEADLINE_SCALE = 100.0


@dataclass(frozen=True)
class ScoreBreakdown:
    """The adjusted score of one task, split into its components.

    Args:
        task_id: The task this breakdown belongs to.
        value_part: base_value * weight_value.
        deadline_bonus: Normalised deadline bonus on a 0 to 100 scale.
        deadline_part: deadline_bonus * weight_deadline.
        mandatory_part: mandatory_bonus if the task is mandatory, else 0.
        unlock_count: Number of tasks that directly depend on this task.
        unlock_part: dependency_unlock_bonus * unlock_count.
        difficulty_penalty: difficulty * weight_difficulty (subtracted).
        risk_penalty: risk_level * weight_risk (subtracted).
        total: The final adjusted score.
    """

    task_id: str
    value_part: float
    deadline_bonus: float
    deadline_part: float
    mandatory_part: float
    unlock_count: int
    unlock_part: float
    difficulty_penalty: float
    risk_penalty: float
    total: float


def deadline_bonuses(tasks):
    """Normalise deadlines onto a 0 to 100 scale (earliest = 100).

    If every task has the same deadline there is no urgency difference, so
    every bonus is 0.

    Args:
        tasks: Mapping of task_id to Task.

    Returns:
        A dict mapping task_id to its deadline bonus.
    """
    deadlines = [t.deadline for t in tasks.values()]
    earliest, latest = min(deadlines), max(deadlines)
    span = latest - earliest
    if span == 0:
        return {task_id: 0.0 for task_id in tasks}
    return {
        task_id: DEADLINE_SCALE * (latest - t.deadline) / span
        for task_id, t in tasks.items()
    }


def compute_adjusted_scores(dataset, graph):
    """Compute the adjusted score of every task.

    Args:
        dataset: The loaded Dataset (tasks and policy).
        graph: The DependencyGraph for the same dataset, used for the
            direct unlock count.

    Returns:
        A dict mapping task_id to ScoreBreakdown, in task file order.
    """
    policy = dataset.policy
    bonuses = deadline_bonuses(dataset.tasks)
    scores = {}
    for task_id, task in dataset.tasks.items():
        unlock_count = graph.direct_unlock_count(task_id)
        value_part = task.base_value * policy.weight_value
        deadline_part = bonuses[task_id] * policy.weight_deadline
        mandatory_part = policy.mandatory_bonus if task.mandatory else 0.0
        unlock_part = policy.dependency_unlock_bonus * unlock_count
        difficulty_penalty = task.difficulty * policy.weight_difficulty
        risk_penalty = task.risk_level * policy.weight_risk
        total = (value_part + deadline_part + mandatory_part + unlock_part
                 - difficulty_penalty - risk_penalty)
        scores[task_id] = ScoreBreakdown(
            task_id=task_id,
            value_part=value_part,
            deadline_bonus=bonuses[task_id],
            deadline_part=deadline_part,
            mandatory_part=mandatory_part,
            unlock_count=unlock_count,
            unlock_part=unlock_part,
            difficulty_penalty=difficulty_penalty,
            risk_penalty=risk_penalty,
            total=total,
        )
    return scores


def tie_break_key(rule, task):
    """Return the sort key that implements the policy's tie-break rule.

    Args:
        rule: The tie_break_rule text from the policy file.
        task: The Task being ranked.

    Returns:
        A sortable value; smaller sorts first.

    Raises:
        ValueError: If the rule is not one this program implements.
    """
    if rule == "highest_base_value_first":
        return -task.base_value
    raise ValueError(f"Unsupported tie_break_rule: {rule!r}")


def rank_tasks(dataset, scores, per_hour=True):
    """Rank all tasks from best to worst, applying the policy tie-break.

    Args:
        dataset: The loaded Dataset.
        scores: Mapping of task_id to ScoreBreakdown.
        per_hour: If True rank by adjusted score per hour of duration,
            otherwise by the raw adjusted score.

    Returns:
        A list of task IDs, best first. Ties on the score are broken by the
        policy's tie_break_rule, then by task_id so the order is stable.

    Raises:
        ValueError: If the policy's tie_break_rule is not supported.
    """
    rule = dataset.policy.tie_break_rule

    def sort_key(task_id):
        task = dataset.tasks[task_id]
        metric = scores[task_id].total
        if per_hour:
            metric /= task.duration
        return (-round(metric, 9), tie_break_key(rule, task), task_id)

    return sorted(dataset.tasks, key=sort_key)


def write_scores_csv(path, dataset, scores):
    """Save every task's score components to a CSV file.

    Args:
        path: Where to write the file (parent folders are created).
        dataset: The loaded Dataset.
        scores: Mapping of task_id to ScoreBreakdown.
    """
    per_hour_rank = {t: i + 1 for i, t in enumerate(rank_tasks(dataset, scores))}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "task_id", "mandatory", "duration", "base_value", "deadline",
        "difficulty", "risk_level", "unlock_count", "value_part",
        "deadline_bonus", "deadline_part", "mandatory_part", "unlock_part",
        "difficulty_penalty", "risk_penalty", "adjusted_score",
        "score_per_hour", "rank_by_score_per_hour",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for task_id, task in dataset.tasks.items():
            s = scores[task_id]
            writer.writerow([
                task_id, "yes" if task.mandatory else "no", task.duration,
                task.base_value, task.deadline, task.difficulty,
                task.risk_level, s.unlock_count, f"{s.value_part:.3f}",
                f"{s.deadline_bonus:.3f}", f"{s.deadline_part:.3f}",
                f"{s.mandatory_part:.3f}", f"{s.unlock_part:.3f}",
                f"{s.difficulty_penalty:.3f}", f"{s.risk_penalty:.3f}",
                f"{s.total:.3f}", f"{s.total / task.duration:.3f}",
                per_hour_rank[task_id],
            ])