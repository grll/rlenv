"""
Dataclass-based environment definition.

This module provides the core Env dataclass and convenience constructors for creating
RL environments with minimal boilerplate.
"""

from dataclasses import dataclass, field
from typing import Callable, Iterator, Optional, Union, Any
from .types import (
    Task,
    Observation,
    StepResult,
    Trajectory,
    RuntimeContext,
    DockerRuntimeConfig,
    DockerComposeRuntimeConfig,
    ServiceConfig,
    EpisodeConfig
)


# Type aliases for cleaner signatures
RuntimeConfigType = Union[DockerRuntimeConfig, DockerComposeRuntimeConfig]
RuntimeFn = Callable[[Task], RuntimeConfigType]
DatasetFn = Callable[[], Iterator[Task]]
ResetFn = Callable[[Task, RuntimeContext], Observation]
StepFn = Callable[[str, RuntimeContext], StepResult]
ScoreFn = Callable[[Trajectory], float]
HookFn = Callable[[Any], None]


@dataclass
class Env:
    """
    Minimal dataclass-based environment definition.

    This class defines an RL environment through a set of function fields,
    providing maximum flexibility with minimal boilerplate.

    Example:
        >>> env = Env(
        ...     name="my_env",
        ...     runtime_fn=lambda t: DockerRuntimeConfig(image="python:3.11"),
        ...     dataset_fn=lambda: load_jsonl("tasks.jsonl"),
        ...     reset_fn=lambda t, r: Observation(content=t.prompt),
        ...     step_fn=lambda a, r: http_step(r.main_url, "/execute", a)
        ... )
    """

    name: str
    max_turns: int = 10
    timeout: int = 30
    episode_timeout: int = 300

    # Core functions as fields
    runtime_fn: Optional[RuntimeFn] = None
    dataset_fn: Optional[DatasetFn] = None
    reset_fn: Optional[ResetFn] = None
    step_fn: Optional[StepFn] = None
    score_fn: Optional[ScoreFn] = None

    # Optional lifecycle hooks
    on_ready: Optional[Callable[[Task, RuntimeContext], None]] = None
    on_end: Optional[Callable[[Trajectory, RuntimeContext], None]] = None
    on_error: Optional[Callable[[Exception, RuntimeContext], None]] = None

    # Additional configuration
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        """Initialize default implementations if not provided."""
        # Default score function: sum of rewards
        if self.score_fn is None:
            self.score_fn = self._default_score_fn

        # Validate required functions
        self._validate()

    def _default_score_fn(self, trajectory: Trajectory) -> float:
        """Default scoring: return total reward."""
        return trajectory.total_reward

    def _validate(self):
        """Validate that required functions are provided."""
        # runtime_fn, reset_fn, and step_fn are optional for flexibility
        # but users should provide them for functional environments
        pass

    def get_episode_config(self) -> EpisodeConfig:
        """Create an EpisodeConfig from this environment's settings."""
        return EpisodeConfig(
            max_turns=self.max_turns,
            timeout=self.timeout,
            episode_timeout=self.episode_timeout
        )

    def __str__(self) -> str:
        return f"Env(name={self.name}, max_turns={self.max_turns})"

    def __repr__(self) -> str:
        return self.__str__()


def simple_env(
    name: str,
    image: str,
    dataset_path: str,
    step_endpoint: str = "/step",
    max_turns: int = 10,
    timeout: int = 30,
    ports: Optional[dict] = None,
    environment: Optional[dict] = None
) -> Env:
    """
    Create a simple single-container environment.

    This is a convenience constructor for the most common use case:
    a single Docker container that exposes an HTTP API for stepping.

    Args:
        name: Environment name
        image: Docker image to use
        dataset_path: Path to JSONL file with tasks
        step_endpoint: HTTP endpoint for stepping (default: "/step")
        max_turns: Maximum turns per episode
        timeout: Timeout per step in seconds
        ports: Port mappings (default: {"8000": 8000})
        environment: Environment variables to pass to container

    Returns:
        Configured Env instance

    Example:
        >>> env = simple_env(
        ...     name="python_code",
        ...     image="python:3.11",
        ...     dataset_path="tasks.jsonl",
        ...     step_endpoint="/execute"
        ... )
    """
    from .shortcuts import load_jsonl, http_step, docker_runtime

    if ports is None:
        ports = {"8000": 8000}

    return Env(
        name=name,
        max_turns=max_turns,
        timeout=timeout,
        runtime_fn=docker_runtime(
            image=image,
            ports=ports,
            environment=environment or {}
        ),
        dataset_fn=lambda: load_jsonl(dataset_path),
        reset_fn=lambda t, r: Observation(content=t.prompt),
        step_fn=lambda a, r: http_step(r.main_url, step_endpoint, a)
    )


def compose_env(
    name: str,
    compose_file: str,
    dataset_path: str,
    step_endpoint: str = "/step",
    main_service: str = "main",
    main_port: int = 8000,
    max_turns: int = 10,
    timeout: int = 30
) -> Env:
    """
    Create a Docker Compose environment.

    This constructor is for environments that need multiple services
    defined in a Docker Compose file.

    Args:
        name: Environment name
        compose_file: Path to docker-compose.yml file
        dataset_path: Path to JSONL file with tasks
        step_endpoint: HTTP endpoint for stepping
        main_service: Name of the main service to interact with
        main_port: Port of the main service
        max_turns: Maximum turns per episode
        timeout: Timeout per step in seconds

    Returns:
        Configured Env instance

    Example:
        >>> env = compose_env(
        ...     name="web_app",
        ...     compose_file="docker-compose.yml",
        ...     dataset_path="tasks.jsonl",
        ...     main_service="web"
        ... )
    """
    from .shortcuts import load_jsonl, http_step, compose_runtime

    return Env(
        name=name,
        max_turns=max_turns,
        timeout=timeout,
        runtime_fn=compose_runtime(
            compose_file=compose_file,
            main_service=main_service
        ),
        dataset_fn=lambda: load_jsonl(dataset_path),
        reset_fn=lambda t, r: Observation(content=t.prompt),
        step_fn=lambda a, r: http_step(r.main_url, step_endpoint, a)
    )


def dynamic_env(
    name: str,
    runtime_fn: RuntimeFn,
    dataset_path: str,
    step_endpoint: str = "/step",
    max_turns: int = 10,
    timeout: int = 30,
    reset_fn: Optional[ResetFn] = None,
    score_fn: Optional[ScoreFn] = None
) -> Env:
    """
    Create an environment with dynamic runtime configuration.

    This constructor allows for runtime configurations that vary per task,
    useful when different tasks need different container setups.

    Args:
        name: Environment name
        runtime_fn: Function that returns RuntimeConfig based on task
        dataset_path: Path to JSONL file with tasks
        step_endpoint: HTTP endpoint for stepping
        max_turns: Maximum turns per episode
        timeout: Timeout per step in seconds
        reset_fn: Custom reset function (optional)
        score_fn: Custom scoring function (optional)

    Returns:
        Configured Env instance

    Example:
        >>> def get_runtime(task):
        ...     image = f"python:{task.metadata['python_version']}"
        ...     return DockerRuntimeConfig(image=image)
        >>> env = dynamic_env(
        ...     name="python_versions",
        ...     runtime_fn=get_runtime,
        ...     dataset_path="tasks.jsonl"
        ... )
    """
    from .shortcuts import load_jsonl, http_step

    if reset_fn is None:
        reset_fn = lambda t, r: Observation(content=t.prompt)

    return Env(
        name=name,
        max_turns=max_turns,
        timeout=timeout,
        runtime_fn=runtime_fn,
        dataset_fn=lambda: load_jsonl(dataset_path),
        reset_fn=reset_fn,
        step_fn=lambda a, r: http_step(r.main_url, step_endpoint, a),
        score_fn=score_fn
    )


def custom_env(
    name: str,
    runtime_fn: RuntimeFn,
    dataset_fn: DatasetFn,
    reset_fn: ResetFn,
    step_fn: StepFn,
    score_fn: Optional[ScoreFn] = None,
    max_turns: int = 10,
    timeout: int = 30,
    on_ready: Optional[HookFn] = None,
    on_end: Optional[HookFn] = None
) -> Env:
    """
    Create a fully customized environment.

    This constructor provides complete control over all environment functions.
    Use this when the convenience constructors don't fit your use case.

    Args:
        name: Environment name
        runtime_fn: Function to get runtime configuration
        dataset_fn: Function to load dataset
        reset_fn: Function to reset environment
        step_fn: Function to take a step
        score_fn: Function to score trajectory (optional)
        max_turns: Maximum turns per episode
        timeout: Timeout per step in seconds
        on_ready: Hook called when runtime is ready
        on_end: Hook called when episode ends

    Returns:
        Configured Env instance
    """
    return Env(
        name=name,
        max_turns=max_turns,
        timeout=timeout,
        runtime_fn=runtime_fn,
        dataset_fn=dataset_fn,
        reset_fn=reset_fn,
        step_fn=step_fn,
        score_fn=score_fn,
        on_ready=on_ready,
        on_end=on_end
    )
