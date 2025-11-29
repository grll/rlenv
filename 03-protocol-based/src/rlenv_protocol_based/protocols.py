"""Protocol definitions for structural typing in the RL environment framework.

Protocols enable duck typing with runtime checking. Any class that implements
the required methods can be used as an Environment, without explicit inheritance.
"""

from typing import Protocol, Iterator, runtime_checkable
from .types import (
    Task,
    Observation,
    StepResult,
    RuntimeConfig,
    RuntimeContext,
    Trajectory,
)


@runtime_checkable
class RuntimeProvider(Protocol):
    """Protocol for providing runtime configuration for tasks.

    Any class implementing this can provide Docker/Compose/Local configs
    dynamically based on the task.
    """

    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Get runtime configuration for a specific task.

        Args:
            task: The task to get runtime configuration for

        Returns:
            RuntimeConfig appropriate for the task
        """
        ...


@runtime_checkable
class DatasetProvider(Protocol):
    """Protocol for providing a dataset of tasks.

    Any class implementing this can serve as a task provider.
    """

    def get_dataset(self) -> Iterator[Task]:
        """Get an iterator of tasks.

        Returns:
            Iterator yielding Task instances
        """
        ...


@runtime_checkable
class Resettable(Protocol):
    """Protocol for resetting the environment with a new task.

    Any class implementing this can be used to reset an environment.
    """

    def reset(self, task: Task, runtime: RuntimeContext) -> Observation:
        """Reset the environment with a new task.

        Args:
            task: The task to reset with
            runtime: The active runtime context

        Returns:
            Initial observation after reset
        """
        ...


@runtime_checkable
class Steppable(Protocol):
    """Protocol for stepping through the environment.

    Any class implementing this can process actions.
    """

    def step(self, action: str, runtime: RuntimeContext) -> StepResult:
        """Take a step in the environment.

        Args:
            action: The action to take (as string)
            runtime: The active runtime context

        Returns:
            Result of the step including observation and reward
        """
        ...


@runtime_checkable
class Scorable(Protocol):
    """Protocol for scoring trajectories.

    Any class implementing this can evaluate episode quality.
    """

    def score(self, trajectory: Trajectory) -> float:
        """Score a complete trajectory.

        Args:
            trajectory: The trajectory to score

        Returns:
            Score for the trajectory (typically 0.0 to 1.0)
        """
        ...


@runtime_checkable
class Cleanable(Protocol):
    """Protocol for cleaning up environment resources.

    Any class implementing this can clean up after execution.
    """

    def cleanup(self, runtime: RuntimeContext) -> None:
        """Clean up environment resources.

        Args:
            runtime: The runtime context to clean up
        """
        ...


@runtime_checkable
class Environment(RuntimeProvider, DatasetProvider, Resettable, Steppable, Scorable, Protocol):
    """Complete environment protocol combining all required capabilities.

    Any class implementing all these methods and attributes can be used as
    an Environment without inheriting from a base class.

    Required Attributes:
        name: Environment name
        max_turns: Maximum turns per episode

    Required Methods:
        get_runtime: Provide runtime configuration
        get_dataset: Provide task dataset
        reset: Reset environment with task
        step: Take action in environment
        score: Score trajectory
    """

    name: str
    max_turns: int


@runtime_checkable
class FullEnvironment(Environment, Cleanable, Protocol):
    """Extended environment protocol with cleanup support.

    Includes all Environment capabilities plus cleanup.
    """
    pass


# Type guards for protocol checking
def is_runtime_provider(obj: object) -> bool:
    """Check if object implements RuntimeProvider protocol."""
    return isinstance(obj, RuntimeProvider)


def is_dataset_provider(obj: object) -> bool:
    """Check if object implements DatasetProvider protocol."""
    return isinstance(obj, DatasetProvider)


def is_resettable(obj: object) -> bool:
    """Check if object implements Resettable protocol."""
    return isinstance(obj, Resettable)


def is_steppable(obj: object) -> bool:
    """Check if object implements Steppable protocol."""
    return isinstance(obj, Steppable)


def is_scorable(obj: object) -> bool:
    """Check if object implements Scorable protocol."""
    return isinstance(obj, Scorable)


def is_environment(obj: object) -> bool:
    """Check if object implements Environment protocol."""
    return isinstance(obj, Environment)


def is_full_environment(obj: object) -> bool:
    """Check if object implements FullEnvironment protocol."""
    return isinstance(obj, FullEnvironment)
