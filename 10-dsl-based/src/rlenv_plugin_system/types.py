"""Type definitions for the RL environment framework."""

from dataclasses import dataclass, field
from typing import Any, Optional, Iterator
from enum import Enum


class RuntimeType(Enum):
    """Types of runtime environments."""
    DOCKER = "docker"
    DOCKER_COMPOSE = "docker_compose"
    PROCESS = "process"
    MOCK = "mock"


@dataclass
class Task:
    """A task to be solved by the agent."""
    id: str
    prompt: str
    metadata: dict[str, Any] = field(default_factory=dict)
    expected_output: Optional[str] = None
    timeout: Optional[float] = None

    def __str__(self) -> str:
        return f"Task(id={self.id}, prompt={self.prompt[:50]}...)"


@dataclass
class Observation:
    """Observation returned after an action."""
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    turn: int = 0
    error: Optional[str] = None

    def __str__(self) -> str:
        return f"Observation(turn={self.turn}, text={self.text[:50]}...)"


@dataclass
class StepResult:
    """Result of a step in the environment."""
    observation: Observation
    reward: float = 0.0
    done: bool = False
    info: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"StepResult(done={self.done}, reward={self.reward}, obs={self.observation})"


@dataclass
class RuntimeConfig:
    """Base configuration for runtime environments."""
    runtime_type: RuntimeType
    timeout: float = 300.0
    env_vars: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DockerRuntimeConfig(RuntimeConfig):
    """Configuration for Docker-based runtime."""
    image: str = "python:3.11"
    command: Optional[list[str]] = None
    volumes: dict[str, dict[str, str]] = field(default_factory=dict)
    ports: dict[str, int] = field(default_factory=dict)
    network_mode: Optional[str] = None
    working_dir: Optional[str] = None

    def __post_init__(self):
        self.runtime_type = RuntimeType.DOCKER


@dataclass
class ComposeRuntimeConfig(RuntimeConfig):
    """Configuration for Docker Compose runtime."""
    compose_file: str = "docker-compose.yml"
    service_name: str = "app"
    project_name: Optional[str] = None

    def __post_init__(self):
        self.runtime_type = RuntimeType.DOCKER_COMPOSE


@dataclass
class ProcessRuntimeConfig(RuntimeConfig):
    """Configuration for local process runtime."""
    command: list[str] = field(default_factory=list)
    cwd: Optional[str] = None
    shell: bool = False

    def __post_init__(self):
        self.runtime_type = RuntimeType.PROCESS


class RuntimeContext:
    """Abstract base class for runtime context."""

    def __init__(self, config: RuntimeConfig):
        self.config = config
        self.metadata: dict[str, Any] = {}

    def start(self) -> None:
        """Start the runtime environment."""
        raise NotImplementedError

    def stop(self) -> None:
        """Stop the runtime environment."""
        raise NotImplementedError

    def execute(self, command: str) -> tuple[str, str, int]:
        """Execute a command in the runtime.

        Returns:
            (stdout, stderr, return_code)
        """
        raise NotImplementedError

    def is_ready(self) -> bool:
        """Check if runtime is ready to accept commands."""
        raise NotImplementedError

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


@dataclass
class TrajectoryStep:
    """A single step in a trajectory."""
    action: str
    observation: Observation
    reward: float
    done: bool
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trajectory:
    """A complete trajectory through an environment."""
    task: Task
    steps: list[TrajectoryStep] = field(default_factory=list)
    total_reward: float = 0.0
    success: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_step(self, action: str, result: StepResult) -> None:
        """Add a step to the trajectory."""
        step = TrajectoryStep(
            action=action,
            observation=result.observation,
            reward=result.reward,
            done=result.done,
            info=result.info
        )
        self.steps.append(step)
        self.total_reward += result.reward
        if result.done:
            self.success = result.reward > 0

    def __len__(self) -> int:
        return len(self.steps)

    def __str__(self) -> str:
        return f"Trajectory(task={self.task.id}, steps={len(self.steps)}, reward={self.total_reward:.2f}, success={self.success})"


@dataclass
class DatasetStats:
    """Statistics about a dataset."""
    total_tasks: int = 0
    loaded_tasks: int = 0
    errors: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
