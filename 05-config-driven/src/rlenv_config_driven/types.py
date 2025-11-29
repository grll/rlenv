"""Type definitions for config-driven RL environment framework."""

from typing import TypedDict, Any, Literal, Protocol
from enum import Enum


class RuntimeType(str, Enum):
    """Supported runtime types."""
    DOCKER = "docker"
    DOCKER_COMPOSE = "docker-compose"
    LOCAL = "local"


class DatasetType(str, Enum):
    """Supported dataset types."""
    JSONL = "jsonl"
    JSON = "json"
    CSV = "csv"
    FUNCTION = "function"


class StepType(str, Enum):
    """Supported step execution types."""
    HTTP = "http"
    FUNCTION = "function"
    SHELL = "shell"


class ScoringType(str, Enum):
    """Supported scoring types."""
    FINAL_REWARD = "final_reward"
    CUMULATIVE = "cumulative"
    AVERAGE = "average"
    CUSTOM = "custom"


class TaskDict(TypedDict, total=False):
    """Task data structure."""
    id: str
    prompt: str
    metadata: dict[str, Any]
    expected_output: Any
    test_cases: list[dict[str, Any]]


class StepDict(TypedDict):
    """A single step in a trajectory."""
    action: str
    observation: str
    reward: float
    done: bool
    info: dict[str, Any]


class TrajectoryDict(TypedDict):
    """Complete trajectory for a task."""
    task_id: str
    task: TaskDict
    steps: list[StepDict]
    total_reward: float
    success: bool
    metadata: dict[str, Any]


class ResetResult(TypedDict):
    """Result of environment reset."""
    observation: str
    info: dict[str, Any]


class StepResult(TypedDict):
    """Result of environment step."""
    observation: str
    reward: float
    done: bool
    truncated: bool
    info: dict[str, Any]


class RuntimeInfo(TypedDict):
    """Runtime information."""
    type: str
    container_id: str | None
    service_name: str | None
    endpoint: str | None


class DatasetLoader(Protocol):
    """Protocol for dataset loaders."""

    def __call__(self) -> list[TaskDict]:
        """Load and return tasks."""
        ...


class StepExecutor(Protocol):
    """Protocol for step executors."""

    def execute(self, action: str, context: dict[str, Any]) -> dict[str, Any]:
        """Execute an action and return the response."""
        ...


class RuntimeConfig(TypedDict, total=False):
    """Runtime configuration."""
    type: str
    image: str
    compose_file: str
    runtime_selector: str
    image_template: str
    compose_rules: list[dict[str, Any]]
    environment: dict[str, str]
    volumes: list[str]
    ports: dict[str, int]


class DatasetConfig(TypedDict, total=False):
    """Dataset configuration."""
    type: str
    path: str
    function: str
    params: dict[str, Any]


class StepConfig(TypedDict, total=False):
    """Step configuration."""
    type: str
    endpoint: str
    function: str
    command: str
    request_template: dict[str, Any] | str
    observation_template: str
    done_condition: str
    reward_rules: list[dict[str, Any]]


class ResetConfig(TypedDict, total=False):
    """Reset configuration."""
    prompt_template: str
    initial_state: dict[str, Any]
    setup_commands: list[str]


class ScoringConfig(TypedDict, total=False):
    """Scoring configuration."""
    type: str
    expression: str
    weights: dict[str, float]


class EnvConfig(TypedDict):
    """Complete environment configuration."""
    name: str
    max_turns: int
    runtime: RuntimeConfig
    dataset: DatasetConfig
    reset: ResetConfig
    step: StepConfig
    scoring: ScoringConfig
