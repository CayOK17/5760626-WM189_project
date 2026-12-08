"""Dependency graph: adjacency lists, cycle detection, ordering and validation.

An edge (predecessor, successor) means the predecessor must be completed
before the successor. The graph is stored as two adjacency lists, one for
successors (what a task unlocks) and one for predecessors (what a task
needs). Only the standard library is used.
"""

import heapq


class CycleError(Exception):
    """Raised when a dependency cycle makes an ordering impossible.

    Args:
        cycle: The tasks forming the cycle, first task repeated at the end,
            for example ["T001", "T002", "T003", "T001"].
    """

    def __init__(self, cycle):
        self.cycle = list(cycle)
        super().__init__("Dependency cycle detected: " + " -> ".join(self.cycle))


class DependencyGraph:
    """A directed dependency graph over task IDs.

    Args:
        task_ids: All task IDs, in file order (used for deterministic ties).
        edges: Iterable of (predecessor_id, successor_id) pairs.

    Raises:
        ValueError: If an edge mentions a task ID that is not in task_ids.
    """

    def __init__(self, task_ids, edges):
        self.task_ids = list(task_ids)
        self._index = {t: i for i, t in enumerate(self.task_ids)}
        self._successors = {t: [] for t in self.task_ids}
        self._predecessors = {t: [] for t in self.task_ids}
        for pred, succ in edges:
            if pred not in self._index or succ not in self._index:
                raise ValueError(f"Edge ({pred}, {succ}) refers to an unknown task")
            if succ not in self._successors[pred]:
                self._successors[pred].append(succ)
                self._predecessors[succ].append(pred)

    @classmethod
    def from_dataset(cls, dataset):
        """Build the graph for a loaded Dataset.

        Args:
            dataset: A Dataset from loader.load_dataset.

        Returns:
            A DependencyGraph.
        """
        return cls(dataset.tasks.keys(), dataset.dependencies)

    @property
    def edge_count(self):
        """Return the number of distinct dependency edges."""
        return sum(len(s) for s in self._successors.values())

    def successors(self, task_id):
        """Return the tasks that directly depend on task_id.

        Args:
            task_id: The task to look up.

        Returns:
            A list of task IDs.
        """
        return list(self._successors[task_id])

    def predecessors(self, task_id):
        """Return the tasks that task_id directly depends on.

        Args:
            task_id: The task to look up.

        Returns:
            A list of task IDs.
        """
        return list(self._predecessors[task_id])

    def direct_unlock_count(self, task_id):
        """Return how many tasks directly depend on task_id.

        Args:
            task_id: The task to look up.

        Returns:
            The number of direct successors (used by the adjusted score).
        """
        return len(self._successors[task_id])

    def find_cycle(self, nodes=None):
        """Find one dependency cycle, if any, using an iterative DFS.

        Args:
            nodes: Optional subset of task IDs; only edges between these
                tasks are considered. Defaults to every task.

        Returns:
            A list of task IDs forming a cycle with the first task repeated
            at the end (a self-dependency gives ["T001", "T001"]), or None
            if there is no cycle.
        """
        allowed = set(self.task_ids if nodes is None else nodes)
        white, grey, black = 0, 1, 2
        colour = {t: white for t in allowed}

        def children(task):
            return iter([s for s in self._successors[task] if s in allowed])

        for start in self.task_ids:
            if start not in allowed or colour[start] != white:
                continue
            colour[start] = grey
            path = [start]
            stack = [children(start)]
            while stack:
                advanced = False
                for nxt in stack[-1]:
                    if colour[nxt] == grey:
                        return path[path.index(nxt):] + [nxt]
                    if colour[nxt] == white:
                        colour[nxt] = grey
                        path.append(nxt)
                        stack.append(children(nxt))
                        advanced = True
                        break
                if not advanced:
                    colour[path.pop()] = black
                    stack.pop()
        return None

    def topological_order(self, nodes=None, key=None):
        """Return a dependency-respecting order using Kahn's algorithm.

        Whenever several tasks are free to run, the one with the smallest
        key is taken first, so the result is deterministic.

        Args:
            nodes: Optional subset of task IDs to order; only edges between
                these tasks matter. Defaults to every task.
            key: Optional function task_id -> sortable value used to choose
                between free tasks (for example deadline). Ties fall back
                to file order.

        Returns:
            A list of task IDs with every prerequisite before its successors.

        Raises:
            CycleError: If the tasks contain a dependency cycle.
        """
        allowed = set(self.task_ids if nodes is None else nodes)
        indegree = {
            t: sum(1 for p in self._predecessors[t] if p in allowed) for t in allowed
        }

        def entry(task):
            rank = key(task) if key is not None else 0
            return (rank, self._index[task], task)

        ready = [entry(t) for t in allowed if indegree[t] == 0]
        heapq.heapify(ready)
        order = []
        while ready:
            task = heapq.heappop(ready)[2]
            order.append(task)
            for succ in self._successors[task]:
                if succ in allowed:
                    indegree[succ] -= 1
                    if indegree[succ] == 0:
                        heapq.heappush(ready, entry(succ))
        if len(order) != len(allowed):
            raise CycleError(self.find_cycle(allowed))
        return order

    def prerequisites(self, task_id):
        """Return every task that must come before task_id (transitive).

        Terminates even if the graph has a cycle.

        Args:
            task_id: The task to look up.

        Returns:
            A set of task IDs, not including task_id itself unless it sits
            on a cycle.
        """
        seen = set()
        stack = list(self._predecessors[task_id])
        while stack:
            task = stack.pop()
            if task not in seen:
                seen.add(task)
                stack.extend(self._predecessors[task])
        return seen

    def closure(self, task_ids):
        """Return the given tasks plus all of their prerequisites.

        Args:
            task_ids: Iterable of task IDs.

        Returns:
            A dependency-closed set of task IDs.
        """
        result = set(task_ids)
        for task_id in list(result):
            result |= self.prerequisites(task_id)
        return result

    def validate_selection(self, selected, order=None):
        """Check that a selection (and optionally its order) is valid.

        A selection is valid if every selected task's direct prerequisites
        are also selected (this makes it dependency-closed). If an order is
        given, it must also contain exactly the selected tasks, with no
        repeats, and place every prerequisite before the task that needs it.

        Args:
            selected: Iterable of selected task IDs.
            order: Optional list giving the proposed schedule order.

        Returns:
            A list of problem descriptions. An empty list means valid.
        """
        chosen = set(selected)
        problems = []
        for task in sorted(chosen, key=self._index.get):
            if task not in self._index:
                problems.append(f"{task} is selected but is not a known task")
                continue
            for pred in self._predecessors[task]:
                if pred not in chosen:
                    problems.append(
                        f"{task} is selected but its prerequisite {pred} is not"
                    )
        if order is not None:
            problems.extend(self._order_problems(chosen, list(order)))
        return problems

    def _order_problems(self, chosen, order):
        """List the ways an order fails to match a selection.

        Args:
            chosen: The set of selected task IDs.
            order: The proposed schedule as a list of task IDs.

        Returns:
            A list of problem descriptions (empty if the order is fine).
        """
        problems = []
        if len(order) != len(set(order)):
            problems.append("The order contains a repeated task")
        if set(order) != chosen:
            extra = sorted(set(order) - chosen)
            missing = sorted(chosen - set(order))
            problems.append(
                f"The order does not match the selection (extra: {extra}, "
                f"missing: {missing})"
            )
        position = {t: i for i, t in enumerate(order)}
        for pred, succ in self.edges():
            if pred in position and succ in position and position[pred] > position[succ]:
                problems.append(
                    f"{pred} must come before {succ} but appears after it"
                )
        return problems

    def edges(self):
        """Return all dependency edges as (predecessor, successor) pairs.

        Returns:
            A list of tuples in task file order.
        """
        return [(p, s) for p in self.task_ids for s in self._successors[p]]


def total_duration(tasks, task_ids):
    """Add up the durations of some tasks.

    Args:
        tasks: Mapping of task_id to Task.
        task_ids: Iterable of task IDs.

    Returns:
        The total duration in hours.
    """
    return sum(tasks[t].duration for t in task_ids)