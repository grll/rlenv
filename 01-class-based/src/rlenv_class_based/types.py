"""Type definitions for the RL environment framework."""

from dataclasses import dataclass, field
from typing import Any, Literal
from abc import ABC, abstractmethod


@dataclass
class RuntimeConfig(ABC):
    """Base class for runtime configurations."""

    @abstractmethod
    def get_type(self) -> str:
        """Return the runtime type identifier."""
        pass


@dataclass
class DockerRuntimeConfig(RuntimeConfig):
    """Configuration for Docker-based runtime."""

    image: str
    command: list[str] | None = None
    environment: dict[str, str] = field(default_factory=dict)
    ports: dict[int, int] = field(default_factory=dict)  # container_port -> host_port
    volumes: dict[str, dict[str, str]] = field(default_factory=dict)  # host_path -> {"bind": container_path, "mode": "rw"}
    network_mode: str | None = None
    working_dir: str | None = None
    health_check_path: str = "/health"
    health_check_timeout: int = 30

    def get_type(self) -> str:
        return "docker"


@dataclass
class DockerComposeRuntimeConfig(RuntimeConfig):
    """Configuration for Docker Compose-based runtime."""

    compose_file_content: str  # YAML content for docker-compose.yml
    service_name: str  # The main service to interact with
    environment: dict[str, str] = field(default_factory=dict)
    health_check_path: str = "/health"
    health_check_timeout: int = 30
    project_name_prefix: str = "rlenv"

    def get_type(self) -> str:
        return "docker-compose"


@dataclass
class LocalRuntimeConfig(RuntimeConfig):
    """Configuration for local process-based runtime."""

    command: list[str]
    environment: dict[str, str] = field(default_factory=dict)
    working_dir: str | None = None
    health_check_url: str | None = None
    health_check_timeout: int = 10

    def get_type(self) -> str:
        return "local"


@dataclass
class RuntimeContext:
    """Runtime context containing information about a running environment."""

    task_id: str
    runtime_type: str
    container_id: str | None = None
    process_id: int | None = None
    main_url: str | None = None  # Primary URL for HTTP communication
    ports: dict[int, int] = field(default_factory=dict)  # container_port -> host_port
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate runtime context."""
        if self.runtime_type in ("docker", "docker-compose") and not self.container_id:
            raise ValueError(f"container_id is required for {self.runtime_type} runtime")
        if self.runtime_type == "local" and not self.process_id:
            raise ValueError("process_id is required for local runtime")


@dataclass
class Task:
    """Represents a single task/episode in the environment."""

    id: str
    prompt: str
    metadata: dict[str, Any] = field(default_factory=dict)
    reference_solution: str | None = None
    test_cases: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert task to dictionary for serialization."""
        return {
            "id": self.id,
            "prompt": self.prompt,
            "metadata": self.metadata,
            "reference_solution": self.reference_solution,
            "test_cases": self.test_cases,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Task":
        """Create task from dictionary."""
        return cls(
            id=data["id"],
            prompt=data["prompt"],
            metadata=data.get("metadata", {}),
            reference_solution=data.get("reference_solution"),
            test_cases=data.get("test_cases", []),
        )


@dataclass
class Observation:
    """Observation returned from the environment."""

    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert observation to dictionary for serialization."""
        return {
            "content": self.content,
            "metadata": self.metadata,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Observation":
        """Create observation from dictionary."""
        return cls(
            content=data["content"],
            metadata=data.get("metadata", {}),
            error=data.get("error"),
        )


@dataclass
class StepResult:
    """Result from a single environment step."""

    observation: Observation
    done: bool
    reward: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert step result to dictionary for serialization."""
        return {
            "observation": self.observation.to_dict(),
            "done": self.done,
            "reward": self.reward,
            "info": self.info,
            "truncated": self.truncated,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StepResult":
        """Create step result from dictionary."""
        return cls(
            observation=Observation.from_dict(data["observation"]),
            done=data["done"],
            reward=data.get("reward", 0.0),
            info=data.get("info", {}),
            truncated=data.get("truncated", False),
        )


@dataclass
class TrajectoryStep:
    """A single step in a trajectory."""

    action: str
    observation: Observation
    reward: float
    done: bool
    info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert trajectory step to dictionary for serialization."""
        return {
            "action": self.action,
            "observation": self.observation.to_dict(),
            "reward": self.reward,
            "done": self.done,
            "info": self.info,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrajectoryStep":
        """Create trajectory step from dictionary."""
        return cls(
            action=data["action"],
            observation=Observation.from_dict(data["observation"]),
            reward=data["reward"],
            done=data["done"],
            info=data.get("info", {}),
        )


@dataclass
class Trajectory:
    """Complete trajectory for a task episode."""

    task: Task
    initial_observation: Observation
    steps: list[TrajectoryStep] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_step(self, action: str, result: StepResult) -> None:
        """Add a step to the trajectory."""
        self.steps.append(
            TrajectoryStep(
                action=action,
                observation=result.observation,
                reward=result.reward,
                done=result.done,
                info=result.info,
            )
        )

    def total_reward(self) -> float:
        """Calculate total reward for the trajectory."""
        return sum(step.reward for step in self.steps)

    def to_dict(self) -> dict[str, Any]:
        """Convert trajectory to dictionary for serialization."""
        return {
            "task": self.task.to_dict(),
            "initial_observation": self.initial_observation.to_dict(),
            "steps": [step.to_dict() for step in self.steps],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Trajectory":
        """Create trajectory from dictionary."""
        return cls(
            task=Task.from_dict(data["task"]),
            initial_observation=Observation.from_dict(data["initial_observation"]),
            steps=[TrajectoryStep.from_dict(step) for step in data.get("steps", [])],
            metadata=data.get("metadata", {}),
        )


@dataclass
class ScoredDataGroup:
    """A group of trajectories with scores for training."""

    trajectories: list[Trajectory]
    scores: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate that trajectories and scores have matching lengths."""
        if len(self.trajectories) != len(self.scores):
            raise ValueError(
                f"Number of trajectories ({len(self.trajectories)}) "
                f"must match number of scores ({len(self.scores)})"
            )

    def to_dict(self) -> dict[str, Any]:
        """Convert scored data group to dictionary for serialization."""
        return {
            "trajectories": [traj.to_dict() for traj in self.trajectories],
            "scores": self.scores,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScoredDataGroup":
        """Create scored data group from dictionary."""
        return cls(
            trajectories=[Trajectory.from_dict(traj) for traj in data["trajectories"]],
            scores=data["scores"],
            metadata=data.get("metadata", {}),
        )
