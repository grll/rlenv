"""Type definitions for the RL environment framework."""

from dataclasses import dataclass, field
from typing import Any, Literal
from enum import Enum


class RuntimeType(str, Enum):
    """Type of runtime environment."""
    DOCKER = "docker"
    DOCKER_COMPOSE = "docker_compose"
    LOCAL = "local"


@dataclass
class Task:
    """A task to be executed in the environment.

    Attributes:
        id: Unique identifier for the task
        description: Human-readable description of the task
        metadata: Additional task-specific data (e.g., image names, config)
    """
    id: str
    description: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Observation:
    """Observation returned after reset or step.

    Attributes:
        output: The main output/response from the environment
        metadata: Additional observation data (e.g., logs, state)
        done: Whether the episode is complete
    """
    output: str
    metadata: dict[str, Any] = field(default_factory=dict)
    done: bool = False


@dataclass
class StepResult:
    """Result of taking a step in the environment.

    Attributes:
        observation: The observation after the step
        reward: Immediate reward for this step (optional)
        done: Whether the episode is complete
        truncated: Whether the episode was truncated (e.g., max turns)
        info: Additional information about the step
    """
    observation: Observation
    reward: float = 0.0
    done: bool = False
    truncated: bool = False
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class Action:
    """An action taken by the agent.

    Attributes:
        content: The action content (e.g., command, code, text)
        metadata: Additional action data
    """
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trajectory:
    """A complete trajectory (episode) through the environment.

    Attributes:
        task: The task that was executed
        steps: List of (action, observation) pairs
        final_reward: Final reward for the trajectory
        metadata: Additional trajectory data
    """
    task: Task
    steps: list[tuple[Action, Observation]] = field(default_factory=list)
    final_reward: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ServiceConfig:
    """Configuration for a Docker service.

    Attributes:
        image: Docker image name
        ports: Port mappings (host:container)
        environment: Environment variables
        volumes: Volume mappings
        command: Override command
    """
    image: str
    ports: dict[str, str] = field(default_factory=dict)
    environment: dict[str, str] = field(default_factory=dict)
    volumes: dict[str, str] = field(default_factory=dict)
    command: str | None = None


@dataclass
class DockerRuntimeConfig:
    """Configuration for a Docker runtime.

    Attributes:
        image: Docker image to run
        ports: Port mappings (host:container)
        environment: Environment variables
        volumes: Volume mappings
        command: Command to run in container
    """
    image: str
    ports: dict[str, str] = field(default_factory=dict)
    environment: dict[str, str] = field(default_factory=dict)
    volumes: dict[str, str] = field(default_factory=dict)
    command: str | None = None

    @property
    def runtime_type(self) -> RuntimeType:
        return RuntimeType.DOCKER


@dataclass
class DockerComposeRuntimeConfig:
    """Configuration for a Docker Compose runtime.

    Attributes:
        services: Dictionary of service name to ServiceConfig
        networks: Network configurations
    """
    services: dict[str, ServiceConfig]
    networks: dict[str, Any] = field(default_factory=dict)

    @property
    def runtime_type(self) -> RuntimeType:
        return RuntimeType.DOCKER_COMPOSE


@dataclass
class LocalRuntimeConfig:
    """Configuration for a local (no container) runtime.

    Attributes:
        working_dir: Working directory for execution
        environment: Environment variables
    """
    working_dir: str = "."
    environment: dict[str, str] = field(default_factory=dict)

    @property
    def runtime_type(self) -> RuntimeType:
        return RuntimeType.LOCAL


# Union type for all runtime configs
RuntimeConfig = DockerRuntimeConfig | DockerComposeRuntimeConfig | LocalRuntimeConfig


@dataclass
class RuntimeContext:
    """Active runtime context for environment execution.

    Attributes:
        config: The runtime configuration
        container_id: Docker container ID (if applicable)
        container_ids: Docker container IDs for compose (if applicable)
        metadata: Additional runtime metadata (e.g., ports, IPs)
    """
    config: RuntimeConfig
    container_id: str | None = None
    container_ids: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EnvironmentMetadata:
    """Metadata about an environment implementation.

    Attributes:
        name: Environment name
        description: Environment description
        max_turns: Maximum turns per episode
        version: Environment version
    """
    name: str
    description: str = ""
    max_turns: int = 10
    version: str = "0.1.0"
