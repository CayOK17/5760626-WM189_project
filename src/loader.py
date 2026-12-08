"""Load and sanity-check the generated WM189 CSV files.

The loader only checks that the files are well formed (columns, number
formats, known task IDs). It deliberately does NOT reject cycles or
self-dependencies, because dependency validation belongs to graph.py and
Test 4 needs a cyclic file to load successfully.
"""

import csv
from dataclasses import fields
from pathlib import Path

from src.models import Dataset, Policy, Task

FILE_PREFIX = "wm189_"

TASK_COLUMNS = (
    "task_id", "task_name", "task_type", "duration", "base_value",
    "deadline", "difficulty", "risk_level", "mandatory",
)
DEPENDENCY_COLUMNS = ("predecessor_task", "successor_task")
POLICY_COLUMNS = tuple(f.name for f in fields(Policy))


class DataError(Exception):
    """Raised when a generated CSV file is missing or malformed."""


def build_path(data_dir, kind, student_id):
    """Build the path of a generated CSV file.

    Args:
        data_dir: Folder containing the generated CSVs.
        kind: File kind, e.g. "tasks", "policy" or "greedy_failure_tasks".
        student_id: Student ID used when the files were generated.

    Returns:
        A Path such as data/wm189_tasks_5760626.csv.
    """
    return Path(data_dir) / f"{FILE_PREFIX}{kind}_{student_id}.csv"


def read_rows(path, required_columns):
    """Read a CSV into a list of dicts with whitespace stripped.

    Args:
        path: Path of the CSV file.
        required_columns: Column names that must appear in the header.

    Returns:
        A list of row dicts (empty if the file only has a header).

    Raises:
        DataError: If the file is missing or lacks a required column.
    """
    if not path.exists():
        raise DataError(f"Missing file: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        missing = [c for c in required_columns if c not in header]
        if missing:
            raise DataError(f"{path.name}: missing column(s) {missing}")
        return [{k: (v or "").strip() for k, v in row.items()} for row in reader]


def _number(row, column, kind, path):
    """Convert one CSV field to int or float, with a readable error.

    Args:
        row: The row dict.
        column: Column to convert.
        kind: int or float.
        path: File being read (used in the error message only).

    Returns:
        The converted number.

    Raises:
        DataError: If the value cannot be converted.
    """
    try:
        return kind(row[column])
    except ValueError:
        raise DataError(
            f"{path.name}: column '{column}' has invalid value {row[column]!r}"
        ) from None


def load_tasks(path):
    """Load the tasks CSV.

    Args:
        path: Path of the tasks CSV.

    Returns:
        A dict mapping task_id to Task, in file order.

    Raises:
        DataError: On duplicate IDs, bad numbers or a bad mandatory flag.
    """
    tasks = {}
    for row in read_rows(path, TASK_COLUMNS):
        task_id = row["task_id"]
        if task_id in tasks:
            raise DataError(f"{path.name}: duplicate task_id {task_id}")
        flag = row["mandatory"].lower()
        if flag not in ("yes", "no"):
            raise DataError(f"{path.name}: {task_id} has mandatory={row['mandatory']!r}")
        duration = _number(row, "duration", int, path)
        if duration <= 0:
            raise DataError(f"{path.name}: {task_id} has non-positive duration")
        tasks[task_id] = Task(
            task_id=task_id,
            task_name=row["task_name"],
            task_type=row["task_type"],
            duration=duration,
            base_value=_number(row, "base_value", int, path),
            deadline=_number(row, "deadline", int, path),
            difficulty=_number(row, "difficulty", int, path),
            risk_level=_number(row, "risk_level", int, path),
            mandatory=(flag == "yes"),
        )
    return tasks


def load_dependencies(path, tasks):
    """Load the dependencies CSV (an empty file with a header is allowed).

    Args:
        path: Path of the dependencies CSV.
        tasks: Loaded tasks dict, used to check that every ID exists.

    Returns:
        A list of (predecessor_id, successor_id) pairs, duplicates removed.

    Raises:
        DataError: If an edge refers to a task that does not exist.
    """
    edges = []
    seen = set()
    for row in read_rows(path, DEPENDENCY_COLUMNS):
        edge = (row["predecessor_task"], row["successor_task"])
        for task_id in edge:
            if task_id not in tasks:
                raise DataError(f"{path.name}: unknown task {task_id} in edge {edge}")
        if edge not in seen:
            seen.add(edge)
            edges.append(edge)
    return edges


def load_policy(path):
    """Load the single-row policy CSV.

    Args:
        path: Path of the policy CSV.

    Returns:
        A Policy object.

    Raises:
        DataError: If the file does not have exactly one row, or a limit is
            not positive.
    """
    rows = read_rows(path, POLICY_COLUMNS)
    if len(rows) != 1:
        raise DataError(f"{path.name}: expected exactly 1 policy row, found {len(rows)}")
    row = rows[0]
    values = {}
    for spec in fields(Policy):
        if spec.type in (int, float):
            values[spec.name] = _number(row, spec.name, spec.type, path)
        else:
            values[spec.name] = row[spec.name]
    if values["available_hours"] <= 0 or values["max_tasks"] <= 0:
        raise DataError(f"{path.name}: available_hours and max_tasks must be positive")
    return Policy(**values)


def load_dataset(data_dir, student_id, greedy_failure=False):
    """Load tasks, dependencies and policy for one student.

    The greedy-failure files have no policy of their own, so the main
    policy file is used for both datasets. Use dataclasses.replace on the
    Policy if a test needs different limits (e.g. a tighter available_hours).

    Args:
        data_dir: Folder containing the generated CSVs.
        student_id: Student ID used when the files were generated.
        greedy_failure: If True, load the 4-task greedy-failure files.

    Returns:
        A Dataset.

    Raises:
        DataError: If any file is missing or malformed.
    """
    prefix = "greedy_failure_" if greedy_failure else ""
    task_path = build_path(data_dir, f"{prefix}tasks", student_id)
    dep_path = build_path(data_dir, f"{prefix}dependencies", student_id)
    policy_path = build_path(data_dir, "policy", student_id)

    missing = [p.name for p in (task_path, dep_path, policy_path) if not p.exists()]
    if missing:
        raise DataError(f"Missing file(s) in {Path(data_dir)}: {', '.join(missing)}")

    tasks = load_tasks(task_path)
    return Dataset(
        student_id=str(student_id),
        tasks=tasks,
        dependencies=load_dependencies(dep_path, tasks),
        policy=load_policy(policy_path),
        label="greedy_failure" if greedy_failure else "main",
    )