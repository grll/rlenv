"""Config-driven RL environment framework.

This framework provides a complete solution for creating RL environments
for LLM training through YAML/JSON configuration files.

Key Features:
- Dynamic per-task Docker/Docker Compose runtimes
- Multi-turn agentic loops
- Trajectory collection for training
- Testable in isolation
- Flexible templating with Jinja2
- Multiple execution backends (HTTP, function, shell)

Example:
    >>> from rlenv_config_driven import load_env_config, create_env_from_config
    >>> config = load_env_config("config.yaml")
    >>> env = create_env_from_config(config)
    >>> for task in env.get_dataset():
    ...     reset_result = env.reset(task)
    ...     # Run episode...
    ...     trajectory = env.get_trajectory()
    ...     score = env.score(trajectory)
"""

from .env import ConfigDrivenEnv, run_episode
from .loader import (
    load_env_config,
    load_dataset,
    create_env_from_config,
    save_config,
)
from .schema import (
    EnvConfigSchema,
    RuntimeConfigSchema,
    DatasetConfigSchema,
    ResetConfigSchema,
    StepConfigSchema,
    ScoringConfigSchema,
    RewardRule,
    ComposeRule,
)
from .types import (
    TaskDict,
    StepDict,
    TrajectoryDict,
    ResetResult,
    StepResult,
    RuntimeInfo,
    RuntimeType,
    DatasetType,
    StepType,
    ScoringType,
)
from .templates import TemplateEngine, create_template_engine
from .runtime import RuntimeManager

__version__ = "0.1.0"

__all__ = [
    # Main classes
    "ConfigDrivenEnv",
    "RuntimeManager",
    "TemplateEngine",
    # Loader functions
    "load_env_config",
    "load_dataset",
    "create_env_from_config",
    "save_config",
    # Helper functions
    "run_episode",
    "create_template_engine",
    # Schema classes
    "EnvConfigSchema",
    "RuntimeConfigSchema",
    "DatasetConfigSchema",
    "ResetConfigSchema",
    "StepConfigSchema",
    "ScoringConfigSchema",
    "RewardRule",
    "ComposeRule",
    # Type definitions
    "TaskDict",
    "StepDict",
    "TrajectoryDict",
    "ResetResult",
    "StepResult",
    "RuntimeInfo",
    "RuntimeType",
    "DatasetType",
    "StepType",
    "ScoringType",
    # Version
    "__version__",
]
