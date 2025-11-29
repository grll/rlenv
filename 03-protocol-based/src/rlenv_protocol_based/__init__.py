"""Protocol-Based RL Environment Framework.

This framework uses Python's Protocol (structural typing) for defining RL environments.
No inheritance required - any class implementing the required methods works!

Key Features:
- Duck typing with runtime checks via isinstance()
- No base class inheritance needed
- Mix and match protocols as needed
- Dynamic per-task Docker/Docker Compose runtimes
- Multi-turn agentic loops
- Trajectory collection for training
- Testable in isolation

Example:
    ```python
    from rlenv_protocol_based import Environment, EpisodeRunner, RuntimeManager

    # Just implement the methods - no inheritance!
    class MyEnv:
        name = "my_env"
        max_turns = 10

        def get_runtime(self, task): ...
        def get_dataset(self): ...
        def reset(self, task, runtime): ...
        def step(self, action, runtime): ...
        def score(self, trajectory): ...

    # Works because it implements the Environment protocol
    env = MyEnv()
    assert isinstance(env, Environment)

    # Use with any runner or server
    runner = EpisodeRunner(env)
    ```
"""

# Version
__version__ = "0.1.0"

# Type definitions
from .types import (
    Task,
    Observation,
    StepResult,
    Action,
    Trajectory,
    ServiceConfig,
    DockerRuntimeConfig,
    DockerComposeRuntimeConfig,
    LocalRuntimeConfig,
    RuntimeConfig,
    RuntimeContext,
    RuntimeType,
    EnvironmentMetadata,
)

# Protocol definitions
from .protocols import (
    RuntimeProvider,
    DatasetProvider,
    Resettable,
    Steppable,
    Scorable,
    Cleanable,
    Environment,
    FullEnvironment,
    is_runtime_provider,
    is_dataset_provider,
    is_resettable,
    is_steppable,
    is_scorable,
    is_environment,
    is_full_environment,
)

# Validators
from .validators import (
    ProtocolValidationError,
    validate_runtime_provider,
    validate_dataset_provider,
    validate_resettable,
    validate_steppable,
    validate_scorable,
    validate_cleanable,
    validate_environment,
    validate_full_environment,
    get_protocol_info,
)

# Runtime management
from .runtime import (
    RuntimeManager,
    RuntimeError,
)

# Episode runner
from .runner import (
    EpisodeRunner,
    BatchRunner,
    simple_agent,
    interactive_agent,
)

# Server
from .server import (
    EnvironmentServer,
    create_server,
)

# Examples (optional import)
try:
    from . import example
except ImportError:
    example = None

__all__ = [
    # Version
    "__version__",

    # Types
    "Task",
    "Observation",
    "StepResult",
    "Action",
    "Trajectory",
    "ServiceConfig",
    "DockerRuntimeConfig",
    "DockerComposeRuntimeConfig",
    "LocalRuntimeConfig",
    "RuntimeConfig",
    "RuntimeContext",
    "RuntimeType",
    "EnvironmentMetadata",

    # Protocols
    "RuntimeProvider",
    "DatasetProvider",
    "Resettable",
    "Steppable",
    "Scorable",
    "Cleanable",
    "Environment",
    "FullEnvironment",
    "is_runtime_provider",
    "is_dataset_provider",
    "is_resettable",
    "is_steppable",
    "is_scorable",
    "is_environment",
    "is_full_environment",

    # Validators
    "ProtocolValidationError",
    "validate_runtime_provider",
    "validate_dataset_provider",
    "validate_resettable",
    "validate_steppable",
    "validate_scorable",
    "validate_cleanable",
    "validate_environment",
    "validate_full_environment",
    "get_protocol_info",

    # Runtime
    "RuntimeManager",
    "RuntimeError",

    # Runner
    "EpisodeRunner",
    "BatchRunner",
    "simple_agent",
    "interactive_agent",

    # Server
    "EnvironmentServer",
    "create_server",

    # Examples
    "example",
]
