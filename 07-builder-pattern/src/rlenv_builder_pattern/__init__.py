"""RL Environment Framework with Builder Pattern.

This package provides a fluent builder API for creating RL environments
for LLM training with dynamic Docker/Docker Compose runtimes.

Example:
    >>> from rlenv_builder_pattern import env
    >>>
    >>> # Create a simple environment
    >>> code_env = (
    ...     env("code_execution")
    ...     .with_max_turns(5)
    ...     .with_docker_runtime("python:3.11")
    ...     .with_jsonl_dataset("tasks.jsonl")
    ...     .with_prompt_template("Solve: {{ task.prompt }}")
    ...     .with_http_step("/execute")
    ...     .build()
    ... )
    >>>
    >>> # Run episodes
    >>> from rlenv_builder_pattern import EpisodeRunner
    >>> runner = EpisodeRunner(code_env)
    >>> trajectory = runner.run_episode(task, agent_fn)
    >>>
    >>> # Serve via API
    >>> from rlenv_builder_pattern import create_server
    >>> app = create_server(code_env)
"""

from .types import (
    Task,
    Observation,
    StepResult,
    Turn,
    Trajectory,
    RuntimeConfig,
    RuntimeContext,
    DockerRuntimeConfig,
    DockerComposeRuntimeConfig,
    ServiceConfig,
    TaskStatus,
    DatasetFn,
    RuntimeFn,
    ResetFn,
    StepFn,
    ScoreFn,
    HookFn,
)

from .builder import (
    Env,
    EnvBuilder,
    env,
    load_jsonl,
    render_template,
    http_step,
)

from .runtime import RuntimeManager

from .runner import (
    EpisodeRunner,
    DummyAgent,
    SimpleAgent,
)

from .server import (
    EnvServer,
    create_server,
    run_server,
)


__version__ = "0.1.0"

__all__ = [
    # Core builder
    "env",
    "Env",
    "EnvBuilder",

    # Types
    "Task",
    "Observation",
    "StepResult",
    "Turn",
    "Trajectory",
    "RuntimeConfig",
    "RuntimeContext",
    "DockerRuntimeConfig",
    "DockerComposeRuntimeConfig",
    "ServiceConfig",
    "TaskStatus",

    # Type aliases
    "DatasetFn",
    "RuntimeFn",
    "ResetFn",
    "StepFn",
    "ScoreFn",
    "HookFn",

    # Utilities
    "load_jsonl",
    "render_template",
    "http_step",

    # Runtime
    "RuntimeManager",

    # Runner
    "EpisodeRunner",
    "DummyAgent",
    "SimpleAgent",

    # Server
    "EnvServer",
    "create_server",
    "run_server",
]
