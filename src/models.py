"""Data models for the WM189 task scheduling coursework."""
 
from dataclasses import dataclass
 
 
@dataclass(frozen=True)
class Task:
    """Represents a single schedulable task loaded from the task dataset.
 
    A task contains the attributes used by scheduling algorithms to
    calculate adjusted scores, enforce constraints, evaluate priorities,
    and generate a dependency-respecting schedule.
 
    Attributes:
        task_id: Unique identifier for the task.
        task_name: Human-readable task name.
        task_type: Category or classification of the task.
        duration: Time required to complete the task in hours.
        base_value: Raw business value assigned to the task.
        deadline: Relative deadline used in prioritisation.
        difficulty: Difficulty rating of the task.
        risk_level: Risk rating associated with the task.
        mandatory: Whether the task is marked as mandatory.
    """
 
    task_id: str
    task_name: str
    task_type: str
    duration: int
    base_value: int
    deadline: int
    difficulty: int
    risk_level: int
    mandatory: bool
 
 
@dataclass(frozen=True)
class Policy:
    """Represents the scheduling policy loaded from the policy dataset.
 
    The policy defines the resource constraints, scoring weights,
    mandatory-task behaviour, and prioritisation rules used by the
    scheduling algorithms.
 
    Attributes:
        available_hours: Maximum total duration allowed for selected tasks.
        max_tasks: Maximum number of tasks that may be selected.
        weight_value: Weight applied to task value in scoring.
        weight_deadline: Weight applied to deadline-related scoring.
        weight_risk: Weight applied to task risk penalties.
        weight_difficulty: Weight applied to difficulty penalties.
        dependency_unlock_bonus: Bonus awarded for unlocking dependent tasks.
        mandatory_bonus: Bonus applied to mandatory tasks.
        mandatory_rule: Strategy for handling mandatory tasks.
        priority_policy: Primary rule used when ranking tasks.
        tie_break_rule: Secondary rule used when scores are equal.
    """
 
    available_hours: int
    max_tasks: int
    weight_value: float
    weight_deadline: float
    weight_risk: float
    weight_difficulty: float
    dependency_unlock_bonus: float
    mandatory_bonus: float
    mandatory_rule: str
    priority_policy: str
    tie_break_rule: str
 
 
@dataclass(frozen=True)
class Dataset:
    """Represents a complete scheduling problem instance.
 
    Combines all data required by the scheduling system, including the
    task collection, dependency relationships, policy configuration,
    and metadata identifying the dataset source.
 
    Attributes:
        student_id: Student identifier used to generate the dataset.
        tasks: Mapping of task IDs to Task objects.
        dependencies: Dependency pairs in the form
            (predecessor_task_id, successor_task_id).
        policy: Scheduling policy associated with the dataset.
        label: Optional dataset label used to distinguish scenarios such
            as the main dataset or comparison datasets.
    """
 
    student_id: str
    tasks: dict[str, Task]
    dependencies: list[tuple[str, str]]
    policy: Policy
    label: str = "main"
 
    @property
    def mandatory_ids(self) -> list[str]:
        """Return the IDs of all mandatory tasks.

        Returns:
            A list containing the task IDs of every task marked as
            mandatory, preserving the order in which tasks were loaded.
        """
        return [t.task_id for t in self.tasks.values() if t.mandatory]