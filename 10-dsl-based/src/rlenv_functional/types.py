"""Type definitions for functional RL environment framework.

All types are immutable using frozen dataclasses or NamedTuples.
"""

from dataclasses import dataclass, field
from typing import Any, NamedTuple, Iterator
from enum import Enum


class RuntimeType(Enum):
    """Type of runtime environment."""
    DOCKER = "docker"
    DOCKER_COMPOSE = "docker_compose"
    LOCAL = "local"


@dataclass(frozen=True)
class Task:
    """A single task/episode from the dataset."""
    id: str
    prompt: str
    metadata: dict = field(default_factory=dict)
    expected_output: str | None = None


@dataclass(frozen=True)
class Observation:
    """Observation returned to the agent."""
    content: str
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class StepResult:
    """Result of a single step in the environment."""
    observation: Observation
    reward: float
    done: bool
    info: dict = field(default_factory=dict)


@dataclass(frozen=True)
class EnvState:
    """Immutable environment state passed between steps."""
    turn: int = 0
    history: tuple = ()
    data: dict = field(default_factory=dict)

    def next_turn(self, action: str) -> "EnvState":
        """Create new state for next turn."""
        return EnvState(
            turn=self.turn + 1,
            history=self.history + (action,),
            data=self.data
        )

    def with_data(self, **kwargs) -> "EnvState":
        """Create new state with updated data."""
        new_data = {**self.data, **kwargs}
        return EnvState(
            turn=self.turn,
            history=self.history,
            data=new_data
        )


@dataclass(frozen=True)
class Step:
    """A single step in a trajectory."""
    action: str
    observation: str
    reward: float
    info: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Trajectory:
    """Complete episode trajectory for training."""
    task: Task
    steps: tuple[Step, ...]
    final_score: float = 0.0
    metadata: dict = field(default_factory=dict)

    @property
    def total_reward(self) -> float:
        """Sum of all step rewards."""
        return sum(step.reward for step in self.steps)

    @property
    def length(self) -> int:
        """Number of steps in trajectory."""
        return len(self.steps)


@dataclass(frozen=True)
class DockerRuntimeConfig:
    """Configuration for Docker runtime."""
    image: str
    command: str | None = None
    environment: dict = field(default_factory=dict)
    volumes: dict = field(default_factory=dict)
    network_mode: str = "bridge"
    timeout: int = 300

    @property
    def runtime_type(self) -> RuntimeType:
        return RuntimeType.DOCKER


@dataclass(frozen=True)
class DockerComposeRuntimeConfig:
    """Configuration for Docker Compose runtime."""
    compose_file: str
    service_name: str
    environment: dict = field(default_factory=dict)
    timeout: int = 300

    @property
    def runtime_type(self) -> RuntimeType:
        return RuntimeType.DOCKER_COMPOSE


@dataclass(frozen=True)
class LocalRuntimeConfig:
    """Configuration for local runtime."""
    working_dir: str
    environment: dict = field(default_factory=dict)
    timeout: int = 300

    @property
    def runtime_type(self) -> RuntimeType:
        return RuntimeType.LOCAL


# Union type for all runtime configs
RuntimeConfig = DockerRuntimeConfig | DockerComposeRuntimeConfig | LocalRuntimeConfig


@dataclass(frozen=True)
class RuntimeContext:
    """Active runtime context during episode."""
    config: RuntimeConfig
    container_id: str | None = None
    working_dir: str = "/workspace"
    metadata: dict = field(default_factory=dict)

    def with_container(self, container_id: str) -> "RuntimeContext":
        """Create new context with container ID."""
        return RuntimeContext(
            config=self.config,
            container_id=container_id,
            working_dir=self.working_dir,
            metadata=self.metadata
        )


@dataclass(frozen=True)
class CommandResult:
    """Result of executing a command in runtime."""
    stdout: str
    stderr: str
    exit_code: int
    duration: float = 0.0

    @property
    def success(self) -> bool:
        """Whether command succeeded."""
        return self.exit_code == 0

    @property
    def output(self) -> str:
        """Combined output."""
        return f"{self.stdout}\n{self.stderr}".strip()
