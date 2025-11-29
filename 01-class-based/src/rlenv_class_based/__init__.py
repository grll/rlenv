"""RL Environment Framework - Class-Based Implementation.

A complete framework for creating RL environments for LLM training with:
- Dynamic per-task Docker/Docker Compose runtimes
- Multi-turn agentic loops
- Trajectory collection for training
- HTTP server/client for remote environments

Example:
    ```python
    from rlenv_class_based import BaseEnv, Task, DockerRuntimeConfig, create_server

    class MyEnv(BaseEnv):
        def get_runtime(self, task):
            return DockerRuntimeConfig(
                image=f"python:{task.metadata['version']}",
                ports={8080: 8080}
            )

        def get_dataset(self):
            yield Task(id="1", prompt="Write hello world")

        def reset(self, task, runtime):
            return Observation(content=task.prompt)

        def step(self, action, runtime):
            # Execute action in runtime
            result = requests.post(f"{runtime.main_url}/execute", json={"code": action})
            return StepResult(
                observation=Observation(content=result.text),
                done=True,
                reward=1.0
            )

        def score(self, trajectory):
            return trajectory.total_reward()

    # Create and run server
    app = create_server(MyEnv)
    # Run with: uvicorn module:app
    ```
"""

__version__ = "0.1.0"

# Core types
from .types import (
    RuntimeConfig,
    DockerRuntimeConfig,
    DockerComposeRuntimeConfig,
    LocalRuntimeConfig,
    RuntimeContext,
    Task,
    Observation,
    StepResult,
    TrajectoryStep,
    Trajectory,
    ScoredDataGroup,
)

# Base environment
from .base import BaseEnv

# Runtime management
from .runtime import RuntimeManager

# Server and client
from .server import create_server
from .client import RemoteEnvClient

# Example implementation
from .example import CodeExecutionEnv

__all__ = [
    # Version
    "__version__",
    # Core types
    "RuntimeConfig",
    "DockerRuntimeConfig",
    "DockerComposeRuntimeConfig",
    "LocalRuntimeConfig",
    "RuntimeContext",
    "Task",
    "Observation",
    "StepResult",
    "TrajectoryStep",
    "Trajectory",
    "ScoredDataGroup",
    # Base environment
    "BaseEnv",
    # Runtime management
    "RuntimeManager",
    # Server and client
    "create_server",
    "RemoteEnvClient",
    # Example
    "CodeExecutionEnv",
]
