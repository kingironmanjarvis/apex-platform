"""
APEX Task Planner — Hierarchical task decomposition with dependency resolution
"""
import json, time, uuid
from typing import Dict, List, Optional, Any
from enum import Enum

class TaskStatus(Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    DONE      = "done"
    FAILED    = "failed"
    SKIPPED   = "skipped"

class TaskPriority(Enum):
    LOW    = 1
    MEDIUM = 2
    HIGH   = 3
    URGENT = 4


class Task:
    def __init__(self, title: str, description: str, agent: str,
                 priority: TaskPriority = TaskPriority.MEDIUM,
                 depends_on: List[str] = None, metadata: Dict = None):
        self.id          = str(uuid.uuid4())[:8]
        self.title       = title
        self.description = description
        self.agent       = agent
        self.priority    = priority
        self.depends_on  = depends_on or []
        self.metadata    = metadata or {}
        self.status      = TaskStatus.PENDING
        self.result      = None
        self.error       = None
        self.created_at  = time.time()
        self.started_at  = None
        self.finished_at = None
        self.retries     = 0
        self.max_retries = 2

    @property
    def duration_ms(self) -> Optional[float]:
        if self.started_at and self.finished_at:
            return (self.finished_at - self.started_at) * 1000
        return None

    def to_dict(self) -> Dict:
        return {
            "id":          self.id,
            "title":       self.title,
            "description": self.description,
            "agent":       self.agent,
            "status":      self.status.value,
            "priority":    self.priority.value,
            "depends_on":  self.depends_on,
            "result":      str(self.result)[:500] if self.result else None,
            "error":       self.error,
            "duration_ms": self.duration_ms,
            "retries":     self.retries,
        }

    def __repr__(self):
        return f"Task({self.id}, '{self.title}', {self.status.value})"


class TaskGraph:
    """DAG of tasks with dependency resolution."""

    def __init__(self):
        self.tasks: Dict[str, Task] = {}

    def add(self, task: Task) -> str:
        self.tasks[task.id] = task
        return task.id

    def get_ready(self) -> List[Task]:
        """Return tasks whose dependencies are all DONE."""
        ready = []
        for task in self.tasks.values():
            if task.status != TaskStatus.PENDING:
                continue
            deps_met = all(
                self.tasks.get(dep_id, Task("","","")).status == TaskStatus.DONE
                for dep_id in task.depends_on
            )
            if deps_met:
                ready.append(task)
        return sorted(ready, key=lambda t: t.priority.value, reverse=True)

    def mark_running(self, task_id: str):
        t = self.tasks[task_id]
        t.status     = TaskStatus.RUNNING
        t.started_at = time.time()

    def mark_done(self, task_id: str, result: Any):
        t = self.tasks[task_id]
        t.status      = TaskStatus.DONE
        t.result      = result
        t.finished_at = time.time()

    def mark_failed(self, task_id: str, error: str):
        t = self.tasks[task_id]
        t.status      = TaskStatus.FAILED
        t.error       = error
        t.finished_at = time.time()

    def is_complete(self) -> bool:
        return all(
            t.status in (TaskStatus.DONE, TaskStatus.FAILED, TaskStatus.SKIPPED)
            for t in self.tasks.values()
        )

    def summary(self) -> Dict:
        statuses = [t.status.value for t in self.tasks.values()]
        return {
            "total":   len(self.tasks),
            "done":    statuses.count("done"),
            "failed":  statuses.count("failed"),
            "pending": statuses.count("pending"),
            "running": statuses.count("running"),
        }

    def to_list(self) -> List[Dict]:
        return [t.to_dict() for t in self.tasks.values()]


class Planner:
    """
    Orchestrates task decomposition and execution ordering.
    Uses reasoning engine for complex goal decomposition.
    """

    def __init__(self, reasoning_engine=None):
        self.engine = reasoning_engine
        self.graphs: Dict[str, TaskGraph] = {}

    def decompose(self, goal: str) -> TaskGraph:
        """Use LLM to decompose goal into task graph."""
        if not self.engine:
            raise RuntimeError("Planner requires reasoning engine")

        plan = self.engine.plan(goal)
        graph = TaskGraph()

        id_map: Dict[int, str] = {}  # plan step id → task uuid

        for step in plan.get("subtasks", []):
            deps = []
            for dep_num in step.get("depends_on", []):
                if dep_num in id_map:
                    deps.append(id_map[dep_num])

            task = Task(
                title       = step.get("title", f"Step {step.get('id')}"),
                description = step.get("description", ""),
                agent       = step.get("agent", "coding_agent"),
                depends_on  = deps,
                metadata    = {"estimated_ms": step.get("estimated_ms", 5000)},
            )
            task_id = graph.add(task)
            id_map[step.get("id")] = task_id

        graph_id = str(uuid.uuid4())[:8]
        self.graphs[graph_id] = graph
        return graph

    def create_manual(self, tasks_spec: List[Dict]) -> TaskGraph:
        """Create a task graph from a manual specification list."""
        graph   = TaskGraph()
        id_map  = {}
        for spec in tasks_spec:
            deps = [id_map[d] for d in spec.get("depends_on", []) if d in id_map]
            task = Task(
                title       = spec["title"],
                description = spec.get("description", ""),
                agent       = spec.get("agent", "coding_agent"),
                priority    = TaskPriority(spec.get("priority", 2)),
                depends_on  = deps,
            )
            real_id = graph.add(task)
            id_map[spec.get("id", spec["title"])] = real_id
        return graph
