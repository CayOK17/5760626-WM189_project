
"""
WM189-15 Data Structures and Algorithms 2026

Title: Policy-Driven Dependency Scheduling and Value-Aware Task Selection

How to use
    python generate_main_coursework_data.py 1234567

Outputs:
    tasks_<studentid>.csv
    dependencies_<studentid>.csv
    policy_<studentid>.csv
    greedy_failure_tasks_<studentid>.csv
    greedy_failure_dependencies_<studentid>.csv
    README_main_<studentid>.txt

The generator is deterministic for a given student ID.
"""

import csv
import hashlib
import random
import sys
from pathlib import Path

TASK_TYPES = [
    "security_patch",
    "testing",
    "deployment",
    "data_processing",
    "refactoring",
    "monitoring",
    "documentation",
    "configuration",
]

PRIORITY_POLICIES = [
    "highest_adjusted_score",
    "earliest_deadline",
    "score_per_hour",
    "mandatory_first",
]

TIE_BREAK_RULES = [
    "shortest_duration_first",
    "earliest_deadline_first",
    "lowest_risk_first",
    "highest_base_value_first",
]


def seed_from_student_id(student_id: str) -> int:
    digest = hashlib.sha256(student_id.strip().encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def write_csv(path: Path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def generate_tasks(rng: random.Random, n_tasks: int):
    tasks = []
    mandatory_count = 0
    for i in range(1, n_tasks + 1):
        duration = rng.randint(1, 8)
        base_value = rng.randint(10, 100)
        deadline = rng.randint(8, 70)
        difficulty = rng.randint(1, 10)
        risk_level = rng.randint(1, 5)
        mandatory = "yes" if rng.random() < 0.15 else "no"
        if mandatory == "yes":
            mandatory_count += 1
        tasks.append({
            "task_id": f"T{i:03d}",
            "task_name": f"Task_{i:03d}",
            "task_type": rng.choice(TASK_TYPES),
            "duration": duration,
            "base_value": base_value,
            "deadline": deadline,
            "difficulty": difficulty,
            "risk_level": risk_level,
            "mandatory": mandatory,
        })

    # Ensure at least two mandatory tasks for meaningful policy testing.
    if mandatory_count < 2:
        for idx in rng.sample(range(n_tasks), 2 - mandatory_count):
            tasks[idx]["mandatory"] = "yes"
    return tasks


def generate_acyclic_dependencies(rng: random.Random, tasks, min_edges: int, max_edges: int):
    # To guarantee acyclicity, only create edges from lower topological position to higher position.
    order = tasks[:]
    rng.shuffle(order)
    position = {task["task_id"]: idx for idx, task in enumerate(order)}
    possible_edges = []
    task_ids = [task["task_id"] for task in tasks]

    for u in task_ids:
        for v in task_ids:
            if position[u] < position[v]:
                possible_edges.append((u, v))

    rng.shuffle(possible_edges)
    edge_count = rng.randint(min_edges, min(max_edges, len(possible_edges)))
    selected = possible_edges[:edge_count]

    return [
        {"predecessor_task": u, "successor_task": v}
        for u, v in selected
    ]


def generate_policy(rng: random.Random, tasks):
    total_duration = sum(int(t["duration"]) for t in tasks)
    n_tasks = len(tasks)
    available_hours = rng.randint(max(12, int(total_duration * 0.35)), max(13, int(total_duration * 0.60)))
    max_tasks = rng.randint(max(6, n_tasks // 3), max(7, int(n_tasks * 0.65)))
    return [{
        "available_hours": available_hours,
        "max_tasks": max_tasks,
        "weight_value": round(rng.uniform(1.0, 2.0), 2),
        "weight_deadline": round(rng.uniform(0.5, 1.5), 2),
        "weight_risk": round(rng.uniform(0.4, 1.2), 2),
        "weight_difficulty": round(rng.uniform(0.3, 1.0), 2),
        "dependency_unlock_bonus": rng.randint(2, 8),
        "mandatory_bonus": rng.randint(10, 25),
        "mandatory_rule": "must_include_if_feasible",
        "priority_policy": rng.choice(PRIORITY_POLICIES),
        "tie_break_rule": rng.choice(TIE_BREAK_RULES),
    }]


def generate_greedy_failure_case(student_id: str):
    # Designed so that value-per-hour greedy can select GF1 only, but optimal selection is GF2 + GF3.
    tasks = [
        {"task_id": "GF1", "task_name": "High_ratio_short_task", "task_type": "testing", "duration": 4, "base_value": 9, "deadline": 10, "difficulty": 2, "risk_level": 1, "mandatory": "no"},
        {"task_id": "GF2", "task_name": "Medium_task_A", "task_type": "security_patch", "duration": 5, "base_value": 10, "deadline": 12, "difficulty": 3, "risk_level": 2, "mandatory": "no"},
        {"task_id": "GF3", "task_name": "Medium_task_B", "task_type": "deployment", "duration": 5, "base_value": 10, "deadline": 12, "difficulty": 3, "risk_level": 2, "mandatory": "no"},
        {"task_id": "GF4", "task_name": "Low_value_filler", "task_type": "documentation", "duration": 6, "base_value": 7, "deadline": 20, "difficulty": 2, "risk_level": 1, "mandatory": "no"},
    ]
    deps = []
    return tasks, deps


def main():
    if len(sys.argv) != 2:
        print("Usage: python generate_main_coursework_data.py <student_id>")
        sys.exit(1)

    student_id = sys.argv[1].strip()
    rng = random.Random(seed_from_student_id(student_id))

    # Limits: suitable for at least two strategies while remaining feasible for Level 4/5 coursework.
    n_tasks = rng.randint(28, 42)
    min_edges = max(20, n_tasks - 8)
    max_edges = min(90, n_tasks * 3)

    tasks = generate_tasks(rng, n_tasks)
    dependencies = generate_acyclic_dependencies(rng, tasks, min_edges, max_edges)
    policy = generate_policy(rng, tasks)
    gf_tasks, gf_deps = generate_greedy_failure_case(student_id)

    out_dir = Path(".")
    write_csv(out_dir / f"wm189_tasks_{student_id}.csv", list(tasks[0].keys()), tasks)
    write_csv(out_dir / f"wm189_dependencies_{student_id}.csv", ["predecessor_task", "successor_task"], dependencies)
    write_csv(out_dir / f"wm189_policy_{student_id}.csv", list(policy[0].keys()), policy)
    write_csv(out_dir / f"wm189_greedy_failure_tasks_{student_id}.csv", list(gf_tasks[0].keys()), gf_tasks)
    write_csv(out_dir / f"wm189_greedy_failure_dependencies_{student_id}.csv", ["predecessor_task", "successor_task"], gf_deps)

    readme = f"""WM189 main coursework dataset for student ID {student_id}

Files generated:
- tasks_{student_id}.csv
- dependencies_{student_id}.csv
- policy_{student_id}.csv
- greedy_failure_tasks_{student_id}.csv
- greedy_failure_dependencies_{student_id}.csv

Recommended algorithms to compare:
- Baseline greedy selection using adjusted score, earliest deadline, or score per hour.
- Advanced dynamic programming selection under available_hours and max_tasks, or backtracking with pruning.
- Use a topological-order style check to validate dependency-respecting schedules.


The greedy_failure files are intentionally small and are provided for the required strategy-comparison test.
"""
    (out_dir / f"README_main_{student_id}.txt").write_text(readme, encoding="utf-8")
    print(readme)


if __name__ == "__main__":
    main()
