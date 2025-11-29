"""Core decorator system for defining RL environments."""

from typing import Any, Callable, Dict, Generator, List, Optional, Type, TypeVar
from functools import wraps
import inspect

from .types import (
    Action,
    EnvironmentMetadata,
    Observation,
    RuntimeConfig,
    RuntimeContext,
    StepResult,
    Task,
    Trajectory,
)


T = TypeVar("T")
F = TypeVar("F", bound=Callable[..., Any])


# Constants for decorator metadata
ENV_METADATA_ATTR = "_env_metadata"
RUNTIME_METHOD_ATTR = "_is_runtime"
DATASET_METHOD_ATTR = "_is_dataset"
RESET_METHOD_ATTR = "_is_reset"
STEP_METHOD_ATTR = "_is_step"
SCORE_METHOD_ATTR = "_is_score"
ON_READY_METHOD_ATTR = "_is_on_ready"
ON_END_METHOD_ATTR = "_is_on_end"
VALIDATOR_METHOD_ATTR = "_is_validator"
MIDDLEWARE_ATTR = "_middleware"


class EnvironmentDefinition:
    """Stores the complete definition of an environment from decorators."""

    def __init__(self, cls: Type, metadata: EnvironmentMetadata):
        self.cls = cls
        self.metadata = metadata
        self.runtime_method: Optional[Callable] = None
        self.dataset_method: Optional[Callable] = None
        self.reset_method: Optional[Callable] = None
        self.step_method: Optional[Callable] = None
        self.score_method: Optional[Callable] = None
        self.on_ready_method: Optional[Callable] = None
        self.on_end_method: Optional[Callable] = None
        self.validators: List[Callable] = []
        self.middleware: List[Callable] = []

    def validate(self) -> None:
        """Validate that all required methods are defined."""
        required = {
            "runtime": self.runtime_method,
            "dataset": self.dataset_method,
            "reset": self.reset_method,
            "step": self.step_method,
            "score": self.score_method,
        }

        missing = [name for name, method in required.items() if method is None]
        if missing:
            raise ValueError(
                f"Environment '{self.metadata.name}' is missing required decorators: "
                f"{', '.join(f'@{m}' for m in missing)}"
            )

    def create_instance(self, *args, **kwargs):
        """Create an instance of the environment class."""
        return self.cls(*args, **kwargs)


def env(
    name: str,
    max_turns: int = 10,
    description: Optional[str] = None,
    timeout: Optional[int] = None,
    version: str = "1.0.0",
    tags: Optional[List[str]] = None,
    author: Optional[str] = None,
) -> Callable[[Type[T]], Type[T]]:
    """
    Class decorator to register an RL environment.

    Args:
        name: Unique name for the environment
        max_turns: Maximum number of turns per episode
        description: Human-readable description
        timeout: Episode timeout in seconds
        version: Version string
        tags: List of tags for categorization
        author: Author name

    Example:
        @env(name="code_exec", max_turns=5)
        class CodeExecutionEnv:
            ...
    """

    def decorator(cls: Type[T]) -> Type[T]:
        metadata = EnvironmentMetadata(
            name=name,
            description=description or cls.__doc__,
            max_turns=max_turns,
            timeout=timeout,
            version=version,
            tags=tags or [],
            author=author,
        )

        # Store metadata on the class
        setattr(cls, ENV_METADATA_ATTR, metadata)

        # Register with the global registry (will be imported by registry)
        from .registry import _register_environment

        _register_environment(cls, metadata)

        return cls

    return decorator


def runtime(method: F) -> F:
    """
    Decorator for the runtime configuration method.

    The decorated method should return a RuntimeConfig based on the task.

    Example:
        @runtime
        def get_runtime(self, task: Task) -> RuntimeConfig:
            return DockerRuntimeConfig(image="python:3.11")
    """
    setattr(method, RUNTIME_METHOD_ATTR, True)

    @wraps(method)
    def wrapper(*args, **kwargs):
        return method(*args, **kwargs)

    return wrapper  # type: ignore


def dataset(method: F) -> F:
    """
    Decorator for the dataset loading method.

    The decorated method should yield Task instances.

    Example:
        @dataset
        def load_tasks(self) -> Generator[Task, None, None]:
            for item in data:
                yield Task(id=item["id"], prompt=item["prompt"])
    """
    setattr(method, DATASET_METHOD_ATTR, True)

    @wraps(method)
    def wrapper(*args, **kwargs):
        return method(*args, **kwargs)

    return wrapper  # type: ignore


def reset(method: F) -> F:
    """
    Decorator for the episode reset method.

    The decorated method should initialize the environment and return an initial observation.

    Example:
        @reset
        def initialize(self, task: Task, runtime_ctx: RuntimeContext) -> Observation:
            return Observation(content=f"Solve: {task.prompt}")
    """
    setattr(method, RESET_METHOD_ATTR, True)

    @wraps(method)
    def wrapper(*args, **kwargs):
        return method(*args, **kwargs)

    return wrapper  # type: ignore


def step(method: F) -> F:
    """
    Decorator for the step execution method.

    The decorated method should execute an action and return a StepResult.

    Example:
        @step
        def execute(self, action: Action, runtime_ctx: RuntimeContext) -> StepResult:
            result = runtime_ctx.exec_command(action.content)
            return StepResult(observation=Observation(content=result["output"]))
    """
    setattr(method, STEP_METHOD_ATTR, True)

    @wraps(method)
    def wrapper(*args, **kwargs):
        return method(*args, **kwargs)

    return wrapper  # type: ignore


def score(method: F) -> F:
    """
    Decorator for the trajectory scoring method.

    The decorated method should evaluate a trajectory and return a score.

    Example:
        @score
        def evaluate(self, trajectory: Trajectory) -> float:
            return 1.0 if trajectory.success else 0.0
    """
    setattr(method, SCORE_METHOD_ATTR, True)

    @wraps(method)
    def wrapper(*args, **kwargs):
        return method(*args, **kwargs)

    return wrapper  # type: ignore


def on_ready(method: F) -> F:
    """
    Decorator for the runtime ready callback.

    Called when the runtime environment is ready.

    Example:
        @on_ready
        def setup(self, runtime_ctx: RuntimeContext) -> None:
            runtime_ctx.exec_command("pip install pytest")
    """
    setattr(method, ON_READY_METHOD_ATTR, True)

    @wraps(method)
    def wrapper(*args, **kwargs):
        return method(*args, **kwargs)

    return wrapper  # type: ignore


def on_end(method: F) -> F:
    """
    Decorator for the episode end callback.

    Called when an episode ends.

    Example:
        @on_end
        def cleanup(self, trajectory: Trajectory) -> None:
            print(f"Episode ended with reward: {trajectory.total_reward}")
    """
    setattr(method, ON_END_METHOD_ATTR, True)

    @wraps(method)
    def wrapper(*args, **kwargs):
        return method(*args, **kwargs)

    return wrapper  # type: ignore


def validator(method: F) -> F:
    """
    Decorator for validation methods.

    Validators run on actions/observations to check correctness.

    Example:
        @validator
        def validate_action(self, action: Action) -> bool:
            return len(action.content) > 0
    """
    setattr(method, VALIDATOR_METHOD_ATTR, True)

    @wraps(method)
    def wrapper(*args, **kwargs):
        return method(*args, **kwargs)

    return wrapper  # type: ignore


def middleware(*middleware_funcs: Callable) -> Callable[[Type[T]], Type[T]]:
    """
    Class decorator to add middleware to an environment.

    Middleware can wrap step execution for logging, timing, etc.

    Example:
        def logging_middleware(step_func):
            def wrapper(*args, **kwargs):
                print("Before step")
                result = step_func(*args, **kwargs)
                print("After step")
                return result
            return wrapper

        @middleware(logging_middleware)
        @env(name="my_env", max_turns=5)
        class MyEnv:
            ...
    """

    def decorator(cls: Type[T]) -> Type[T]:
        if not hasattr(cls, MIDDLEWARE_ATTR):
            setattr(cls, MIDDLEWARE_ATTR, [])
        getattr(cls, MIDDLEWARE_ATTR).extend(middleware_funcs)
        return cls

    return decorator


def extract_environment_definition(cls: Type) -> EnvironmentDefinition:
    """
    Extract the complete environment definition from a decorated class.

    Args:
        cls: The decorated class

    Returns:
        EnvironmentDefinition with all decorated methods

    Raises:
        ValueError: If the class is not decorated with @env or missing required decorators
    """
    if not hasattr(cls, ENV_METADATA_ATTR):
        raise ValueError(f"Class {cls.__name__} is not decorated with @env")

    metadata = getattr(cls, ENV_METADATA_ATTR)
    definition = EnvironmentDefinition(cls, metadata)

    # Extract all decorated methods
    for name, method in inspect.getmembers(cls, predicate=inspect.isfunction):
        if hasattr(method, RUNTIME_METHOD_ATTR):
            definition.runtime_method = method
        elif hasattr(method, DATASET_METHOD_ATTR):
            definition.dataset_method = method
        elif hasattr(method, RESET_METHOD_ATTR):
            definition.reset_method = method
        elif hasattr(method, STEP_METHOD_ATTR):
            definition.step_method = method
        elif hasattr(method, SCORE_METHOD_ATTR):
            definition.score_method = method
        elif hasattr(method, ON_READY_METHOD_ATTR):
            definition.on_ready_method = method
        elif hasattr(method, ON_END_METHOD_ATTR):
            definition.on_end_method = method
        elif hasattr(method, VALIDATOR_METHOD_ATTR):
            definition.validators.append(method)

    # Extract middleware
    if hasattr(cls, MIDDLEWARE_ATTR):
        definition.middleware = getattr(cls, MIDDLEWARE_ATTR)

    # Validate the definition
    definition.validate()

    return definition
