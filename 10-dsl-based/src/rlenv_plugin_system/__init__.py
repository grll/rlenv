"""RL Environment Framework with Plugin System.

A complete, production-ready framework for creating RL environments for LLM training,
built on an extensible plugin architecture.

Key Features:
- Plugin-based architecture for extensibility
- Dynamic per-task Docker/Docker Compose runtimes
- Multi-turn agentic loops
- Trajectory collection for training
- Middleware support for cross-cutting concerns
- Built-in plugins for common use cases

Example:
    from rlenv_plugin_system import Env
    from rlenv_plugin_system.plugins import (
        DockerPlugin,
        JSONLDatasetPlugin,
        BashStepPlugin,
        FinalRewardScoringPlugin,
        LoggingMiddleware
    )

    env = (
        Env("code_execution")
        .use(DockerPlugin("python:3.11"))
        .use(JSONLDatasetPlugin("tasks.jsonl"))
        .use(BashStepPlugin())
        .use(FinalRewardScoringPlugin())
        .use(LoggingMiddleware())
    )

    for trajectory in env.collect_trajectories(num_episodes=100):
        # Process trajectory for training
        print(f"Collected trajectory: {trajectory}")
"""

from .types import (
    Task,
    Observation,
    StepResult,
    RuntimeConfig,
    DockerRuntimeConfig,
    ComposeRuntimeConfig,
    ProcessRuntimeConfig,
    RuntimeContext,
    RuntimeType,
    Trajectory,
    TrajectoryStep,
    DatasetStats,
)

from .plugin import (
    Plugin,
    RuntimePlugin,
    DatasetPlugin,
    StepPlugin,
    ScoringPlugin,
    MiddlewarePlugin,
    PluginRegistry,
)

from .env import Env
from .runtime import RuntimeManager

# Import all built-in plugins to trigger registration
from . import plugins

__version__ = "0.1.0"

__all__ = [
    # Core
    "Env",
    "RuntimeManager",
    # Types
    "Task",
    "Observation",
    "StepResult",
    "RuntimeConfig",
    "DockerRuntimeConfig",
    "ComposeRuntimeConfig",
    "ProcessRuntimeConfig",
    "RuntimeContext",
    "RuntimeType",
    "Trajectory",
    "TrajectoryStep",
    "DatasetStats",
    # Plugin system
    "Plugin",
    "RuntimePlugin",
    "DatasetPlugin",
    "StepPlugin",
    "ScoringPlugin",
    "MiddlewarePlugin",
    "PluginRegistry",
    # Submodules
    "plugins",
]
