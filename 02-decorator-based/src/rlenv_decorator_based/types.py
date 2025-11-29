"""Type definitions for the decorator-based RL environment framework."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union
from datetime import datetime


class ActionType(Enum):
    """Types of actions an agent can take."""
    EXECUTE = "execute"
    READ = "read"
    WRITE = "write"
    QUERY = "query"
    SUBMIT = "submit"
    TERMINATE = "terminate"


class RuntimeType(Enum):
    """Types of runtime environments."""
    DOCKER = "docker"
    DOCKER_COMPOSE = "docker_compose"
    LOCAL = "local"
    KUBERNETES = "kubernetes"


@dataclass
class Task:
    """A task instance for the RL environment."""
    id: str
    prompt: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    reference_solution: Optional[str] = None
    test_cases: List[Dict[str, Any]] = field(default_factory=list)
    difficulty: Optional[str] = None
    tags: List[str] = field(default_factory=list)


@dataclass
class Action:
    """An action taken by the agent."""
    type: ActionType
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class Observation:
    """An observation returned to the agent."""
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class StepResult:
    """Result of taking a step in the environment."""
    observation: Observation
    reward: float = 0.0
    done: bool = False
    info: Dict[str, Any] = field(default_factory=dict)
    truncated: bool = False


@dataclass
class RuntimeContext:
    """Context for interacting with the runtime environment."""
    runtime_type: RuntimeType
    container_id: Optional[str] = None
    compose_project: Optional[str] = None
    network_id: Optional[str] = None
    volumes: Dict[str, str] = field(default_factory=dict)
    environment: Dict[str, str] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def exec_command(self, command: str, workdir: Optional[str] = None) -> Dict[str, Any]:
        """Execute a command in the runtime environment (to be implemented by RuntimeManager)."""
        raise NotImplementedError("This method should be set by RuntimeManager")

    def read_file(self, path: str) -> str:
        """Read a file from the runtime environment."""
        raise NotImplementedError("This method should be set by RuntimeManager")

    def write_file(self, path: str, content: str) -> None:
        """Write a file to the runtime environment."""
        raise NotImplementedError("This method should be set by RuntimeManager")


@dataclass
class DockerRuntimeConfig:
    """Configuration for Docker runtime."""
    image: str
    tag: str = "latest"
    command: Optional[Union[str, List[str]]] = None
    environment: Dict[str, str] = field(default_factory=dict)
    volumes: Dict[str, str] = field(default_factory=dict)
    working_dir: Optional[str] = None
    ports: Dict[str, int] = field(default_factory=dict)
    network_mode: Optional[str] = None
    runtime_type: RuntimeType = RuntimeType.DOCKER


@dataclass
class DockerComposeRuntimeConfig:
    """Configuration for Docker Compose runtime."""
    compose_file: str
    services: List[str] = field(default_factory=list)
    environment: Dict[str, str] = field(default_factory=dict)
    project_name: Optional[str] = None
    build: bool = False
    runtime_type: RuntimeType = RuntimeType.DOCKER_COMPOSE


@dataclass
class Trajectory:
    """A complete trajectory/episode."""
    task: Task
    steps: List[tuple[Action, StepResult]] = field(default_factory=list)
    total_reward: float = 0.0
    success: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)
    start_time: datetime = field(default_factory=datetime.now)
    end_time: Optional[datetime] = None

    def add_step(self, action: Action, result: StepResult) -> None:
        """Add a step to the trajectory."""
        self.steps.append((action, result))
        self.total_reward += result.reward
        if result.done:
            self.success = result.info.get("success", False)
            self.end_time = datetime.now()

    def to_dict(self) -> Dict[str, Any]:
        """Convert trajectory to dictionary format."""
        return {
            "task_id": self.task.id,
            "task_prompt": self.task.prompt,
            "steps": [
                {
                    "action": {
                        "type": action.type.value,
                        "content": action.content,
                        "metadata": action.metadata,
                        "timestamp": action.timestamp.isoformat(),
                    },
                    "result": {
                        "observation": {
                            "content": result.observation.content,
                            "metadata": result.observation.metadata,
                            "timestamp": result.observation.timestamp.isoformat(),
                        },
                        "reward": result.reward,
                        "done": result.done,
                        "truncated": result.truncated,
                        "info": result.info,
                    },
                }
                for action, result in self.steps
            ],
            "total_reward": self.total_reward,
            "success": self.success,
            "metadata": self.metadata,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
        }


@dataclass
class EnvironmentMetadata:
    """Metadata about an environment."""
    name: str
    description: Optional[str] = None
    max_turns: int = 10
    timeout: Optional[int] = None  # seconds
    version: str = "1.0.0"
    tags: List[str] = field(default_factory=list)
    author: Optional[str] = None


RuntimeConfig = Union[DockerRuntimeConfig, DockerComposeRuntimeConfig]
