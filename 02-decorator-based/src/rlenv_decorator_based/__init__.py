"""Decorator-based RL environment framework for LLM training."""

from .types import (
    Action,
    ActionType,
    DockerComposeRuntimeConfig,
    DockerRuntimeConfig,
    EnvironmentMetadata,
    Observation,
    RuntimeConfig,
    RuntimeContext,
    RuntimeType,
    StepResult,
    Task,
    Trajectory,
)

from .decorators import (
    env,
    runtime,
    dataset,
    reset,
    step,
    score,
    on_ready,
    on_end,
    validator,
    middleware,
    EnvironmentDefinition,
    extract_environment_definition,
)

from .registry import (
    EnvironmentRegistry,
    get_registry,
    get_environment,
    list_environments,
    discover_environments,
)

from .runtime import RuntimeManager

from .server import (
    EnvironmentServer,
    create_app,
    run_server,
)

__version__ = "1.0.0"

__all__ = [
    # Types
    "Action",
    "ActionType",
    "DockerComposeRuntimeConfig",
    "DockerRuntimeConfig",
    "EnvironmentMetadata",
    "Observation",
    "RuntimeConfig",
    "RuntimeContext",
    "RuntimeType",
    "StepResult",
    "Task",
    "Trajectory",
    # Decorators
    "env",
    "runtime",
    "dataset",
    "reset",
    "step",
    "score",
    "on_ready",
    "on_end",
    "validator",
    "middleware",
    "EnvironmentDefinition",
    "extract_environment_definition",
    # Registry
    "EnvironmentRegistry",
    "get_registry",
    "get_environment",
    "list_environments",
    "discover_environments",
    # Runtime
    "RuntimeManager",
    # Server
    "EnvironmentServer",
    "create_app",
    "run_server",
]
