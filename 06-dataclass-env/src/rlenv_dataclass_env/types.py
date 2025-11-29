"""
Type definitions for the dataclass-based RL environment framework.

All types are defined as dataclasses for minimal boilerplate and declarative style.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from datetime import datetime
from enum import Enum


class RuntimeType(Enum):
    """Types of runtime configurations."""
    DOCKER = "docker"
    DOCKER_COMPOSE = "docker_compose"
    NONE = "none"  # For environments that don't need containers


@dataclass
class Task:
    """A single task/episode for the RL environment."""
    id: str
    prompt: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    expected_output: Optional[str] = None

    def __str__(self) -> str:
        return f"Task(id={self.id}, prompt={self.prompt[:50]}...)"


@dataclass
class Observation:
    """Observation returned after reset or step."""
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"Observation(content={self.content[:100]}...)"


@dataclass
class StepResult:
    """Result of taking a step in the environment."""
    observation: Observation
    reward: float
    done: bool
    info: Dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"StepResult(reward={self.reward}, done={self.done})"


@dataclass
class Step:
    """A single step in a trajectory."""
    action: str
    observation: Observation
    reward: float
    done: bool
    info: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict[str, Any]:
        """Convert step to dictionary for serialization."""
        return {
            "action": self.action,
            "observation": {
                "content": self.observation.content,
                "metadata": self.observation.metadata
            },
            "reward": self.reward,
            "done": self.done,
            "info": self.info,
            "timestamp": self.timestamp.isoformat()
        }


@dataclass
class Trajectory:
    """Complete trajectory of an episode."""
    task: Task
    steps: List[Step] = field(default_factory=list)
    total_reward: float = 0.0
    success: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)
    start_time: datetime = field(default_factory=datetime.now)
    end_time: Optional[datetime] = None

    def add_step(self, step: Step) -> None:
        """Add a step to the trajectory."""
        self.steps.append(step)
        self.total_reward += step.reward
        if step.done:
            self.end_time = datetime.now()

    def to_dict(self) -> Dict[str, Any]:
        """Convert trajectory to dictionary for serialization."""
        return {
            "task": {
                "id": self.task.id,
                "prompt": self.task.prompt,
                "metadata": self.task.metadata
            },
            "steps": [step.to_dict() for step in self.steps],
            "total_reward": self.total_reward,
            "success": self.success,
            "metadata": self.metadata,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "num_steps": len(self.steps)
        }

    def __len__(self) -> int:
        return len(self.steps)


@dataclass
class ServiceConfig:
    """Configuration for a single Docker service."""
    image: str
    ports: Dict[str, int] = field(default_factory=dict)
    environment: Dict[str, str] = field(default_factory=dict)
    volumes: List[str] = field(default_factory=list)
    command: Optional[str] = None
    healthcheck: Optional[Dict[str, Any]] = None
    depends_on: List[str] = field(default_factory=list)

    def to_compose_dict(self) -> Dict[str, Any]:
        """Convert to Docker Compose service definition."""
        config = {"image": self.image}

        if self.ports:
            config["ports"] = [f"{host}:{container}" for host, container in self.ports.items()]

        if self.environment:
            config["environment"] = self.environment

        if self.volumes:
            config["volumes"] = self.volumes

        if self.command:
            config["command"] = self.command

        if self.healthcheck:
            config["healthcheck"] = self.healthcheck

        if self.depends_on:
            config["depends_on"] = self.depends_on

        return config


@dataclass
class DockerRuntimeConfig:
    """Configuration for a single Docker container runtime."""
    image: str
    ports: Dict[str, int] = field(default_factory=dict)
    environment: Dict[str, str] = field(default_factory=dict)
    volumes: List[str] = field(default_factory=list)
    command: Optional[str] = None
    network: str = "bridge"
    auto_remove: bool = True
    detach: bool = True

    runtime_type: RuntimeType = field(default=RuntimeType.DOCKER, init=False)


@dataclass
class DockerComposeRuntimeConfig:
    """Configuration for Docker Compose runtime with multiple services."""
    services: Dict[str, ServiceConfig] = field(default_factory=dict)
    main_service: str = "main"
    compose_file: Optional[str] = None
    project_name: Optional[str] = None
    network: Optional[str] = None

    runtime_type: RuntimeType = field(default=RuntimeType.DOCKER_COMPOSE, init=False)

    def to_compose_yaml(self) -> Dict[str, Any]:
        """Convert to Docker Compose YAML structure."""
        compose = {
            "version": "3.8",
            "services": {
                name: service.to_compose_dict()
                for name, service in self.services.items()
            }
        }

        if self.network:
            compose["networks"] = {
                self.network: {"driver": "bridge"}
            }

        return compose


@dataclass
class RuntimeContext:
    """Runtime context for an active environment instance."""
    runtime_id: str
    task: Task
    config: Any  # DockerRuntimeConfig or DockerComposeRuntimeConfig
    main_url: Optional[str] = None
    service_urls: Dict[str, str] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"RuntimeContext(id={self.runtime_id}, url={self.main_url})"


@dataclass
class EpisodeConfig:
    """Configuration for running an episode."""
    max_turns: int = 10
    timeout: int = 30  # seconds per step
    episode_timeout: int = 300  # seconds for entire episode
    save_trajectory: bool = True
    trajectory_dir: str = "./trajectories"
    raise_on_error: bool = False

    def __post_init__(self):
        """Validate configuration."""
        if self.max_turns <= 0:
            raise ValueError("max_turns must be positive")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")
        if self.episode_timeout <= 0:
            raise ValueError("episode_timeout must be positive")


@dataclass
class BatchConfig:
    """Configuration for running multiple episodes in batch."""
    num_episodes: int = 100
    parallel: int = 1
    shuffle: bool = True
    save_every: int = 10
    output_dir: str = "./batch_results"

    def __post_init__(self):
        """Validate configuration."""
        if self.num_episodes <= 0:
            raise ValueError("num_episodes must be positive")
        if self.parallel <= 0:
            raise ValueError("parallel must be positive")
        if self.save_every <= 0:
            raise ValueError("save_every must be positive")
