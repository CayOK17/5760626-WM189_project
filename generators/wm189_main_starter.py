import csv
import sys
from pathlib import Path
from collections import defaultdict


def read_csv(filename):
    """Read a CSV file and return a list of dictionaries."""
    path = Path(filename)

    if not path.exists():
        raise FileNotFoundError(f"Could not find required file: {filename}")

    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load_dataset(student_id):
    """Load the generated coursework files for one student ID."""
    tasks_file = f"wm189_tasks_{student_id}.csv"
    dependencies_file = f"wm189_dependencies_{student_id}.csv"
    policy_file = f"wm189_policy_{student_id}.csv"

    tasks = read_csv(tasks_file)
    dependencies = read_csv(dependencies_file)
    policy_rows = read_csv(policy_file)

    if len(policy_rows) != 1:
        raise ValueError("The policy file should contain exactly one policy row.")

    policy = policy_rows[0]

    return tasks, dependencies, policy


def build_dependency_graph(tasks, dependencies):
    """
    Build an adjacency-list representation of the task dependency graph.

    Students should complete or adapt this function.
    """
    graph = defaultdict(list)

    for task in tasks:
        graph[task["task_id"]] = []

    for edge in dependencies:
        predecessor = edge["predecessor_task"]
        successor = edge["successor_task"]
        graph[predecessor].append(successor)

    return graph


def compute_adjusted_scores(tasks, dependencies, policy):
    """
    Compute adjusted task scores.

    Students must design and justify their own scoring formula.
    This function should return a dictionary:
        task_id -> adjusted_score
    """
    raise NotImplementedError("Students must implement adjusted score calculation.")


def greedy_strategy(tasks, dependencies, policy):
    """
    Implement a greedy task-selection strategy.

    Students must decide the greedy rule, justify it, and implement it.
    """
    raise NotImplementedError("Students must implement a greedy strategy.")


def dynamic_programming_strategy(tasks, dependencies, policy):
    """
    Optional advanced strategy.

    Students may implement a knapsack-style DP approach here.
    """
    raise NotImplementedError("Students may implement a DP strategy here.")


def backtracking_strategy(tasks, dependencies, policy):
    """
    Optional advanced strategy.

    Students may implement backtracking with pruning here.
    """
    raise NotImplementedError("Students may implement a backtracking strategy here.")


def validate_dependencies(selected_task_ids, schedule_order, dependencies):
    """
    Check whether the proposed schedule respects task dependencies.

    Students should complete or adapt this function.
    """
    raise NotImplementedError("Students must implement dependency validation.")


def summarise_dataset(tasks, dependencies, policy):
    """Print basic dataset information."""
    total_duration = sum(int(task["duration"]) for task in tasks)
    mandatory_count = sum(1 for task in tasks if task["mandatory"].lower() == "yes")

    print("Dataset summary")
    print("----------------")
    print(f"Number of tasks: {len(tasks)}")
    print(f"Number of dependencies: {len(dependencies)}")
    print(f"Total task duration: {total_duration}")
    print(f"Mandatory tasks: {mandatory_count}")
    print(f"Available hours: {policy['available_hours']}")
    print(f"Maximum selected tasks: {policy['max_tasks']}")
    print()


def main():
    if len(sys.argv) != 2:
        print("Usage: python coursework_starter.py <student_id>")
        sys.exit(1)

    student_id = sys.argv[1]

    tasks, dependencies, policy = load_dataset(student_id)
    graph = build_dependency_graph(tasks, dependencies)

    summarise_dataset(tasks, dependencies, policy)

    print("Dependency graph loaded.")
    print("Students should now implement at least two strategies and compare them.")


if __name__ == "__main__":
    main()
