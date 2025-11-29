"""Type definitions for RL environment framework."""

from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional
from enum import Enum


class TaskStatus(Enum):
    """Status of a task."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Task:
    """Represents a single RL task/episode."""
    id: str
    prompt: str
    metadata: dict[str, Any] = field(default_factory=dict)
    expected_output: Optional[str] = None
    test_cases: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert task to dictionary."""
        return {
            "id": self.id,
            "prompt": self.prompt,
            "metadata": self.metadata,
            "expected_output": self.expected_output,
            "test_cases": self.test_cases
        }


@dataclass
class Observation:
    """Observation returned to the agent."""
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert observation to dictionary."""
        return {
            "content": self.content,
            "metadata": self.metadata
        }


@dataclass
class StepResult:
    """Result of a step in the environment."""
    observation: Observation
    reward: float = 0.0
    done: bool = False
    info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert step result to dictionary."""
        return {
            "observation": self.observation.to_dict(),
            "reward": self.reward,
            "done": self.done,
            "info": self.info
        }


@dataclass
class Turn:
    """Represents a single turn in an episode."""
    turn_number: int
    action: str
    observation: Observation
    reward: float
    done: bool
    info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert turn to dictionary."""
        return {
            "turn_number": self.turn_number,
            "action": self.action,
            "observation": self.observation.to_dict(),
            "reward": self.reward,
            "done": self.done,
            "info": self.info
        }


@dataclass
class Trajectory:
    """Complete trajectory of an episode."""
    task: Task
    turns: list[Turn] = field(default_factory=list)
    final_reward: float = 0.0
    success: bool = False
    error: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_turn(self, turn: Turn) -> None:
        """Add a turn to the trajectory."""
        self.turns.append(turn)

    def to_dict(self) -> dict[str, Any]:
        """Convert trajectory to dictionary."""
        return {
            "task": self.task.to_dict(),
            "turns": [turn.to_dict() for turn in self.turns],
            "final_reward": self.final_reward,
            "success": self.success,
            "error": self.error,
            "metadata": self.metadata
        }


@dataclass
class ServiceConfig:
    """Configuration for a Docker service."""
    image: str
    command: Optional[str] = None
    environment: dict[str, str] = field(default_factory=dict)
    ports: list[str] = field(default_factory=list)
    volumes: list[str] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
    healthcheck: Optional[dict[str, Any]] = None


@dataclass
class RuntimeConfig:
    """Base configuration for runtime environment."""
    type: str

    def to_dict(self) -> dict[str, Any]:
        """Convert config to dictionary."""
        return {"type": self.type}


@dataclass
class DockerRuntimeConfig(RuntimeConfig):
    """Configuration for Docker runtime."""
    image: str
    command: Optional[str] = None
    environment: dict[str, str] = field(default_factory=dict)
    ports: list[str] = field(default_factory=list)
    volumes: list[str] = field(default_factory=list)

    def __init__(self, image: str, command: Optional[str] = None,
                 environment: Optional[dict[str, str]] = None,
                 ports: Optional[list[str]] = None,
                 volumes: Optional[list[str]] = None):
        super().__init__(type="docker")
        self.image = image
        self.command = command
        self.environment = environment or {}
        self.ports = ports or []
        self.volumes = volumes or []

    def to_dict(self) -> dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "type": self.type,
            "image": self.image,
            "command": self.command,
            "environment": self.environment,
            "ports": self.ports,
            "volumes": self.volumes
        }


@dataclass
class DockerComposeRuntimeConfig(RuntimeConfig):
    """Configuration for Docker Compose runtime."""
    compose_file: Optional[str] = None
    services: dict[str, ServiceConfig] = field(default_factory=dict)
    main_service: str = "app"

    def __init__(self, compose_file: Optional[str] = None,
                 services: Optional[dict[str, ServiceConfig]] = None,
                 main_service: str = "app"):
        super().__init__(type="compose")
        self.compose_file = compose_file
        self.services = services or {}
        self.main_service = main_service

    def to_dict(self) -> dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "type": self.type,
            "compose_file": self.compose_file,
            "services": {name: svc.__dict__ for name, svc in self.services.items()},
            "main_service": self.main_service
        }


@dataclass
class RuntimeContext:
    """Runtime context for an active environment."""
    container_id: Optional[str] = None
    container_name: Optional[str] = None
    main_url: Optional[str] = None
    service_urls: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert context to dictionary."""
        return {
            "container_id": self.container_id,
            "container_name": self.container_name,
            "main_url": self.main_url,
            "service_urls": self.service_urls,
            "metadata": self.metadata
        }


# Type aliases for callables
DatasetFn = Callable[[], Iterator[Task]]
RuntimeFn = Callable[[Task], RuntimeConfig]
ResetFn = Callable[[Task, RuntimeContext], Observation]
StepFn = Callable[[str, RuntimeContext], StepResult]
ScoreFn = Callable[[Trajectory], float]
HookFn = Callable[..., None]
