"""Type definitions for the RL environment framework."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from abc import ABC, abstractmethod
from enum import Enum


class RuntimeType(Enum):
    """Type of runtime environment."""
    DOCKER = "docker"
    DOCKER_COMPOSE = "compose"
    KUBERNETES = "kubernetes"
    LOCAL = "local"


@dataclass
class Task:
    """Represents a task/episode in the RL environment."""
    id: str
    prompt: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    expected_output: Optional[str] = None
    reference_solution: Optional[str] = None
    test_cases: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class Observation:
    """Observation returned by the environment."""
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    terminal_info: Optional[str] = None


@dataclass
class StepResult:
    """Result of taking a step in the environment."""
    observation: Observation
    reward: float
    done: bool
    truncated: bool = False
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RuntimeConfig(ABC):
    """Base class for runtime configurations."""
    runtime_type: RuntimeType = RuntimeType.LOCAL
    timeout: int = 300
    environment_vars: Dict[str, str] = field(default_factory=dict)

    @abstractmethod
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        pass


@dataclass
class DockerRuntimeConfig(RuntimeConfig):
    """Configuration for Docker container runtime."""
    image: str = "python:3.11"
    memory_limit: str = "4g"
    cpu_limit: float = 2.0
    network_mode: str = "bridge"
    volumes: Dict[str, str] = field(default_factory=dict)
    ports: Dict[int, int] = field(default_factory=dict)

    def __post_init__(self):
        self.runtime_type = RuntimeType.DOCKER

    def to_dict(self) -> Dict[str, Any]:
        return {
            "runtime_type": self.runtime_type.value,
            "image": self.image,
            "memory_limit": self.memory_limit,
            "cpu_limit": self.cpu_limit,
            "network_mode": self.network_mode,
            "volumes": self.volumes,
            "ports": self.ports,
            "timeout": self.timeout,
            "environment_vars": self.environment_vars,
        }


@dataclass
class DockerComposeRuntimeConfig(RuntimeConfig):
    """Configuration for Docker Compose runtime."""
    compose_file: str = ""
    main_service: str = "app"
    services: List[str] = field(default_factory=list)
    project_name: Optional[str] = None

    def __post_init__(self):
        self.runtime_type = RuntimeType.DOCKER_COMPOSE

    def to_dict(self) -> Dict[str, Any]:
        return {
            "runtime_type": self.runtime_type.value,
            "compose_file": self.compose_file,
            "main_service": self.main_service,
            "services": self.services,
            "project_name": self.project_name,
            "timeout": self.timeout,
            "environment_vars": self.environment_vars,
        }


@dataclass
class RuntimeContext:
    """Runtime context information for active environment."""
    task_id: str
    config: RuntimeConfig
    container_id: Optional[str] = None
    main_url: Optional[str] = None
    service_urls: Dict[str, str] = field(default_factory=dict)
    runtime_data: Dict[str, Any] = field(default_factory=dict)

    def is_ready(self) -> bool:
        """Check if runtime is ready to use."""
        return self.container_id is not None and self.main_url is not None


@dataclass
class Episode:
    """Represents a complete episode/trajectory."""
    task: Task
    actions: List[str] = field(default_factory=list)
    observations: List[Observation] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    total_reward: float = 0.0
    steps: int = 0
    success: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_step(self, action: str, observation: Observation, reward: float):
        """Add a step to the episode."""
        self.actions.append(action)
        self.observations.append(observation)
        self.rewards.append(reward)
        self.total_reward += reward
        self.steps += 1

    def to_dict(self) -> Dict[str, Any]:
        """Convert episode to dictionary for serialization."""
        return {
            "task_id": self.task.id,
            "task_prompt": self.task.prompt,
            "actions": self.actions,
            "observations": [{"content": obs.content, "metadata": obs.metadata} for obs in self.observations],
            "rewards": self.rewards,
            "total_reward": self.total_reward,
            "steps": self.steps,
            "success": self.success,
            "metadata": self.metadata,
        }


@dataclass
class TrajectoryBatch:
    """Batch of trajectories for training."""
    episodes: List[Episode] = field(default_factory=list)

    def add_episode(self, episode: Episode):
        """Add an episode to the batch."""
        self.episodes.append(episode)

    def to_dict(self) -> Dict[str, Any]:
        """Convert batch to dictionary."""
        return {
            "num_episodes": len(self.episodes),
            "episodes": [ep.to_dict() for ep in self.episodes],
            "total_steps": sum(ep.steps for ep in self.episodes),
            "mean_reward": sum(ep.total_reward for ep in self.episodes) / len(self.episodes) if self.episodes else 0.0,
            "success_rate": sum(1 for ep in self.episodes if ep.success) / len(self.episodes) if self.episodes else 0.0,
        }
