"""DSL-based RL Environment Framework.

This framework allows you to define RL environments for LLM training using a
simple Domain-Specific Language (DSL).

Features:
- Dynamic per-task Docker/Docker Compose runtimes
- Multi-turn agentic loops
- Trajectory collection for training
- HTTP API for environment serving
- Testable in isolation

Quick Start:
-----------

1. Define an environment in DSL:

    env code_execution:
        max_turns: 5

        runtime:
            type: docker
            image: "python:3.11"

        dataset:
            from: jsonl("tasks.jsonl")

        reset:
            prompt: |
                Solve this coding problem:
                {{ task.prompt }}

        step:
            on extract_code(action, "python"):
                response = http_post(runtime.main_url + "/execute", {"code": matched})
                observation: response.json().output
                reward: 1.0 if response.json().success else 0.0
                done: response.json().success

            default:
                observation: "Please provide code"
                done: false

2. Load and use the environment:

    from rlenv_dsl_based import create_env

    env = create_env("my_env.dsl")
    env.load_tasks()

    # Interactive mode
    env.run_interactive()

    # Or with an agent
    def agent(observation):
        return "some action"

    trajectory = env.run_episode(agent)

3. Serve via HTTP API:

    from rlenv_dsl_based import serve_env

    env = create_env("my_env.dsl")
    env.load_tasks()
    serve_env(env, host="0.0.0.0", port=8080)

CLI Usage:
---------

    # Run interactively
    $ rlenv-dsl run my_env.dsl

    # Serve via HTTP
    $ rlenv-dsl run my_env.dsl --serve

    # Validate DSL
    $ rlenv-dsl validate my_env.dsl

    # Show environment info
    $ rlenv-dsl info my_env.dsl

    # Show grammar
    $ rlenv-dsl grammar
"""

from .dsl import DSLParser, DSLInterpreter, EnvDef, RuntimeDef, DatasetDef, StepDef, ActionHandler
from .env import Env
from .types import Task, RuntimeInfo, EnvState, Step, Trajectory, StepResult, ResetResult
from .server import serve_env, create_app
from .runtime import RuntimeManager
from .example import parse_dsl, create_env
from .builtins import DSL_BUILTINS


__version__ = "0.1.0"

__all__ = [
    # Main API
    "parse_dsl",
    "create_env",
    "serve_env",
    "create_app",

    # Core classes
    "Env",
    "RuntimeManager",
    "DSLParser",
    "DSLInterpreter",

    # AST nodes
    "EnvDef",
    "RuntimeDef",
    "DatasetDef",
    "StepDef",
    "ActionHandler",

    # Types
    "Task",
    "RuntimeInfo",
    "EnvState",
    "Step",
    "Trajectory",
    "StepResult",
    "ResetResult",

    # Built-ins
    "DSL_BUILTINS",

    # Version
    "__version__",
]
