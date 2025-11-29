"""Functional RL Environment Framework.

A pure functional approach to building RL environments for LLM training.
Uses closures, pure functions, and immutable data structures instead of classes.

Quick Start:
    >>> from rlenv_functional import create_env, run_episode
    >>> from rlenv_functional.types import Task, Observation, StepResult, EnvState
    >>>
    >>> # Define environment functions
    >>> def my_reset(task, ctx):
    ...     return Observation(content=task.prompt)
    >>>
    >>> def my_step(action, ctx, state):
    ...     done = "done" in action
    ...     new_state = state.next_turn()
    ...     return StepResult(Observation("ok"), reward=1.0, done=done), new_state
    >>>
    >>> # Create environment
    >>> env = create_env(
    ...     name="my_env",
    ...     runtime_fn=lambda task: DockerRuntimeConfig(image="python:3.11"),
    ...     dataset_fn=lambda: iter([Task(id="1", prompt="test")]),
    ...     reset_fn=my_reset,
    ...     step_fn=my_step,
    ... )
    >>>
    >>> # Run episode
    >>> def policy(obs, state):
    ...     return "done"
    >>> trajectory = run_episode(env, next(env.dataset_fn()), policy)
"""

# Core environment creation
from .env import (
    create_env,
    Env,
    RuntimeFn,
    DatasetFn,
    ResetFn,
    StepFn,
    ScoreFn,
    default_score,
    create_runtime_fn,
    create_static_dataset,
    create_simple_reset,
    wrap_step_fn,
    chain_envs,
)

# Type definitions
from .types import (
    # Core types
    Task,
    Observation,
    StepResult,
    EnvState,
    Step,
    Trajectory,
    # Runtime types
    RuntimeType,
    RuntimeConfig,
    RuntimeContext,
    DockerRuntimeConfig,
    DockerComposeRuntimeConfig,
    LocalRuntimeConfig,
    CommandResult,
)

# Runtime management
from .runtime import (
    create_runtime,
    execute_command,
    copy_to_runtime,
    copy_from_runtime,
    write_file,
    read_file,
    CleanupFn,
)

# Episode running
from .runner import (
    run_episode,
    run_episode_interactive,
    collect_trajectories,
    evaluate_policy,
    create_random_policy,
    create_scripted_policy,
    create_stateful_policy,
    create_replay_policy,
    save_trajectories,
    load_trajectories,
    PolicyFn,
)

# Function combinators
from .combinators import (
    with_retry,
    with_timeout,
    with_logging,
    with_cache,
    compose,
    pipe,
    partial,
    curry,
    throttle,
    debounce,
    identity,
    const,
    flip,
    tap,
)

# Version
__version__ = "0.1.0"

# Public API
__all__ = [
    # Environment
    "create_env",
    "Env",
    "RuntimeFn",
    "DatasetFn",
    "ResetFn",
    "StepFn",
    "ScoreFn",
    "default_score",
    "create_runtime_fn",
    "create_static_dataset",
    "create_simple_reset",
    "wrap_step_fn",
    "chain_envs",
    # Types
    "Task",
    "Observation",
    "StepResult",
    "EnvState",
    "Step",
    "Trajectory",
    "RuntimeType",
    "RuntimeConfig",
    "RuntimeContext",
    "DockerRuntimeConfig",
    "DockerComposeRuntimeConfig",
    "LocalRuntimeConfig",
    "CommandResult",
    # Runtime
    "create_runtime",
    "execute_command",
    "copy_to_runtime",
    "copy_from_runtime",
    "write_file",
    "read_file",
    "CleanupFn",
    # Runner
    "run_episode",
    "run_episode_interactive",
    "collect_trajectories",
    "evaluate_policy",
    "create_random_policy",
    "create_scripted_policy",
    "create_stateful_policy",
    "create_replay_policy",
    "save_trajectories",
    "load_trajectories",
    "PolicyFn",
    # Combinators
    "with_retry",
    "with_timeout",
    "with_logging",
    "with_cache",
    "compose",
    "pipe",
    "partial",
    "curry",
    "throttle",
    "debounce",
    "identity",
    "const",
    "flip",
    "tap",
]
