"""
Dataclass-Based RL Environment Framework

A minimal, declarative framework for creating RL environments with:
- Dataclass-based configuration
- Dynamic per-task Docker/Docker Compose runtimes
- Multi-turn agentic loops
- Trajectory collection for training
- Testable in isolation

Quick Start:
    >>> from rlenv_dataclass_env import simple_env, EpisodeRunner
    >>>
    >>> # Create environment
    >>> env = simple_env(
    ...     name="my_env",
    ...     image="python:3.11",
    ...     dataset_path="tasks.jsonl",
    ...     step_endpoint="/execute"
    ... )
    >>>
    >>> # Run episodes
    >>> runner = EpisodeRunner(env)
    >>> trajectory = runner.run_episode(task, agent_fn)

For more examples, see the `example` module.
"""

__version__ = "0.1.0"

# Core types
from .types import (
    Task,
    Observation,
    StepResult,
    Step,
    Trajectory,
    RuntimeContext,
    RuntimeType,
    ServiceConfig,
    DockerRuntimeConfig,
    DockerComposeRuntimeConfig,
    EpisodeConfig,
    BatchConfig,
)

# Environment
from .env import (
    Env,
    simple_env,
    compose_env,
    dynamic_env,
    custom_env,
)

# Shortcuts
from .shortcuts import (
    # HTTP
    http_step,
    http_reset,
    http_health_check,
    # Dataset loading
    load_jsonl,
    load_json,
    load_yaml,
    # Runtime
    docker_runtime,
    dynamic_docker_runtime,
    compose_runtime,
    dynamic_compose_runtime,
    # Scoring
    binary_score,
    sum_rewards,
    average_reward,
    discounted_return,
)

# Runtime management
from .runtime import RuntimeManager

# Episode running
from .runner import (
    EpisodeRunner,
    simple_agent,
    random_agent,
)

# Server
from .server import (
    EnvServer,
    create_server,
    serve_env,
)

# Public API
__all__ = [
    # Version
    "__version__",

    # Types
    "Task",
    "Observation",
    "StepResult",
    "Step",
    "Trajectory",
    "RuntimeContext",
    "RuntimeType",
    "ServiceConfig",
    "DockerRuntimeConfig",
    "DockerComposeRuntimeConfig",
    "EpisodeConfig",
    "BatchConfig",

    # Environment
    "Env",
    "simple_env",
    "compose_env",
    "dynamic_env",
    "custom_env",

    # Shortcuts
    "http_step",
    "http_reset",
    "http_health_check",
    "load_jsonl",
    "load_json",
    "load_yaml",
    "docker_runtime",
    "dynamic_docker_runtime",
    "compose_runtime",
    "dynamic_compose_runtime",
    "binary_score",
    "sum_rewards",
    "average_reward",
    "discounted_return",

    # Runtime
    "RuntimeManager",

    # Runner
    "EpisodeRunner",
    "simple_agent",
    "random_agent",

    # Server
    "EnvServer",
    "create_server",
    "serve_env",
]
