"""Type definitions for DSL-based RL environment framework."""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
from enum import Enum


class RuntimeType(str, Enum):
    """Supported runtime types."""
    DOCKER = "docker"
    COMPOSE = "compose"


@dataclass
class Task:
    """A single RL task/episode."""
    id: str
    prompt: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    expected_output: Optional[Any] = None

    def __getitem__(self, key: str) -> Any:
        """Allow dict-like access for DSL expressions."""
        if key == "id":
            return self.id
        elif key == "prompt":
            return self.prompt
        elif key == "metadata":
            return self.metadata
        elif key == "expected_output":
            return self.expected_output
        else:
            raise KeyError(f"Unknown task key: {key}")


@dataclass
class RuntimeInfo:
    """Runtime information passed to DSL handlers."""
    type: RuntimeType
    main_url: str
    container_id: Optional[str] = None
    service_name: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Step:
    """A single step in a trajectory."""
    turn: int
    action: str
    observation: str
    reward: float
    done: bool
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Trajectory:
    """A complete episode trajectory."""
    task_id: str
    steps: List[Step] = field(default_factory=list)
    total_reward: float = 0.0
    success: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_step(self, step: Step) -> None:
        """Add a step to the trajectory."""
        self.steps.append(step)
        self.total_reward += step.reward
        if step.done:
            self.success = step.reward > 0


@dataclass
class EnvState:
    """Current state of the environment."""
    task: Task
    runtime: RuntimeInfo
    trajectory: Trajectory
    turn: int = 0
    done: bool = False

    def __getitem__(self, key: str) -> Any:
        """Allow dict-like access for DSL expressions."""
        if key == "task":
            return self.task
        elif key == "runtime":
            return self.runtime
        elif key == "trajectory":
            return self.trajectory
        elif key == "turn":
            return self.turn
        elif key == "done":
            return self.done
        else:
            raise KeyError(f"Unknown state key: {key}")


@dataclass
class StepResult:
    """Result of a step action."""
    observation: str
    reward: float = 0.0
    done: bool = False
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ResetResult:
    """Result of environment reset."""
    observation: str
    task: Task
    info: Dict[str, Any] = field(default_factory=dict)


# Type aliases
DatasetLoader = Callable[[], List[Task]]
TransformFunc = Callable[[Any], Task]
HandlerFunc = Callable[[str, EnvState], StepResult]
ScoreFunc = Callable[[Trajectory], float]
