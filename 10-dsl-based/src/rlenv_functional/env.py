"""Functional environment creation and management.

Environments are created from pure functions, avoiding classes and mutable state.
"""

from dataclasses import dataclass, field
from typing import Callable, Iterator
from .types import (
    Task,
    Observation,
    StepResult,
    EnvState,
    RuntimeConfig,
    RuntimeContext,
    Trajectory,
)


# Type aliases for environment functions
RuntimeFn = Callable[[Task], RuntimeConfig]
DatasetFn = Callable[[], Iterator[Task]]
ResetFn = Callable[[Task, RuntimeContext], Observation]
StepFn = Callable[[str, RuntimeContext, EnvState], tuple[StepResult, EnvState]]
ScoreFn = Callable[[Trajectory], float]


@dataclass(frozen=True)
class Env:
    """Functional environment composed of pure functions.

    This is an immutable data structure that holds references to functions
    rather than being a class with methods.
    """
    name: str
    runtime_fn: RuntimeFn
    dataset_fn: DatasetFn
    reset_fn: ResetFn
    step_fn: StepFn
    score_fn: ScoreFn
    max_turns: int = 10
    metadata: dict = field(default_factory=dict)

    def with_metadata(self, **kwargs) -> "Env":
        """Create new env with updated metadata."""
        new_metadata = {**self.metadata, **kwargs}
        return Env(
            name=self.name,
            runtime_fn=self.runtime_fn,
            dataset_fn=self.dataset_fn,
            reset_fn=self.reset_fn,
            step_fn=self.step_fn,
            score_fn=self.score_fn,
            max_turns=self.max_turns,
            metadata=new_metadata
        )


def create_env(
    name: str,
    runtime_fn: RuntimeFn,
    dataset_fn: DatasetFn,
    reset_fn: ResetFn,
    step_fn: StepFn,
    score_fn: ScoreFn | None = None,
    max_turns: int = 10,
    metadata: dict | None = None,
) -> Env:
    """Create an environment from pure functions.

    Args:
        name: Environment name
        runtime_fn: Function that takes a Task and returns RuntimeConfig
        dataset_fn: Function that returns an iterator of Tasks
        reset_fn: Function that takes (Task, RuntimeContext) and returns initial Observation
        step_fn: Function that takes (action, RuntimeContext, EnvState) and returns (StepResult, EnvState)
        score_fn: Optional function that scores a Trajectory (defaults to total_reward)
        max_turns: Maximum number of turns per episode
        metadata: Optional metadata dict

    Returns:
        Immutable Env data structure

    Example:
        >>> env = create_env(
        ...     name="my_env",
        ...     runtime_fn=lambda task: DockerRuntimeConfig(image="python:3.11"),
        ...     dataset_fn=lambda: iter([Task(id="1", prompt="test")]),
        ...     reset_fn=lambda task, ctx: Observation(content=task.prompt),
        ...     step_fn=my_step_function,
        ... )
    """
    return Env(
        name=name,
        runtime_fn=runtime_fn,
        dataset_fn=dataset_fn,
        reset_fn=reset_fn,
        step_fn=step_fn,
        score_fn=score_fn or default_score,
        max_turns=max_turns,
        metadata=metadata or {}
    )


def default_score(trajectory: Trajectory) -> float:
    """Default scoring function: sum of all rewards."""
    return trajectory.total_reward


def create_runtime_fn(image: str, **kwargs) -> RuntimeFn:
    """Helper to create a simple runtime function.

    Args:
        image: Docker image name
        **kwargs: Additional DockerRuntimeConfig parameters

    Returns:
        RuntimeFn that always returns the same config

    Example:
        >>> runtime_fn = create_runtime_fn("python:3.11", timeout=60)
    """
    from .types import DockerRuntimeConfig

    def runtime_fn(task: Task) -> RuntimeConfig:
        # Can use task metadata to customize runtime
        version = task.metadata.get("version")
        actual_image = f"{image}:{version}" if version else image
        return DockerRuntimeConfig(image=actual_image, **kwargs)

    return runtime_fn


def create_static_dataset(tasks: list[Task]) -> DatasetFn:
    """Create a dataset function from a static list of tasks.

    Args:
        tasks: List of Task objects

    Returns:
        DatasetFn that yields tasks

    Example:
        >>> dataset_fn = create_static_dataset([
        ...     Task(id="1", prompt="task 1"),
        ...     Task(id="2", prompt="task 2"),
        ... ])
    """
    def dataset_fn() -> Iterator[Task]:
        yield from tasks

    return dataset_fn


def create_simple_reset(prompt_template: str = "Task: {prompt}") -> ResetFn:
    """Create a simple reset function from a template.

    Args:
        prompt_template: Template string with {prompt} placeholder

    Returns:
        ResetFn that formats the task prompt

    Example:
        >>> reset_fn = create_simple_reset("Solve: {prompt}")
    """
    def reset_fn(task: Task, runtime_ctx: RuntimeContext) -> Observation:
        content = prompt_template.format(prompt=task.prompt, **task.metadata)
        return Observation(content=content)

    return reset_fn


def wrap_step_fn(
    step_fn: StepFn,
    pre_hook: Callable[[str, RuntimeContext, EnvState], None] | None = None,
    post_hook: Callable[[StepResult, EnvState], None] | None = None,
) -> StepFn:
    """Wrap a step function with pre/post hooks.

    Args:
        step_fn: Original step function
        pre_hook: Optional function called before step
        post_hook: Optional function called after step

    Returns:
        Wrapped StepFn

    Example:
        >>> def log_action(action, ctx, state):
        ...     print(f"Taking action: {action}")
        >>>
        >>> wrapped = wrap_step_fn(original_step, pre_hook=log_action)
    """
    def wrapped(action: str, runtime_ctx: RuntimeContext, state: EnvState) -> tuple[StepResult, EnvState]:
        if pre_hook:
            pre_hook(action, runtime_ctx, state)

        result, new_state = step_fn(action, runtime_ctx, state)

        if post_hook:
            post_hook(result, new_state)

        return result, new_state

    return wrapped


def chain_envs(*envs: Env) -> Env:
    """Chain multiple environments together (experimental).

    Creates a meta-environment that cycles through the given environments.
    The dataset_fn yields tasks from all environments in sequence.

    Args:
        *envs: Variable number of Env objects

    Returns:
        Combined Env
    """
    if not envs:
        raise ValueError("Must provide at least one environment")

    if len(envs) == 1:
        return envs[0]

    def chained_dataset() -> Iterator[Task]:
        for env in envs:
            yield from env.dataset_fn()

    # Use the first env's functions as defaults, but override dataset
    base_env = envs[0]
    return Env(
        name=f"chain({','.join(e.name for e in envs)})",
        runtime_fn=base_env.runtime_fn,
        dataset_fn=chained_dataset,
        reset_fn=base_env.reset_fn,
        step_fn=base_env.step_fn,
        score_fn=base_env.score_fn,
        max_turns=base_env.max_turns,
        metadata={"chained_envs": [e.name for e in envs]}
    )
