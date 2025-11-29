# Dataclass-Based RL Environment Framework

A minimal, declarative framework for creating RL environments for LLM training with maximum flexibility and minimum boilerplate.

## Features

- **Dataclass-Based**: Define environments using simple dataclasses
- **Dynamic Runtimes**: Per-task Docker/Docker Compose configurations
- **Multi-Turn Loops**: Support for agentic multi-turn interactions
- **Trajectory Collection**: Automatic trajectory recording for training
- **Testable**: Easy to test in isolation without containers
- **FastAPI Server**: Built-in HTTP API for environments

## Installation

```bash
cd /home/user/rlenv/06-dataclass-env
pip install -e .
```

With development dependencies:
```bash
pip install -e ".[dev]"
```

## Quick Start

### Simple Environment (One-Liner)

```python
from rlenv_dataclass_env import simple_env, EpisodeRunner, Task

# Create environment
env = simple_env(
    name="python_code",
    image="python:3.11",
    dataset_path="tasks.jsonl",
    step_endpoint="/execute"
)

# Define agent
def my_agent(observation):
    return f"echo '{observation.content}'"

# Run episode
runner = EpisodeRunner(env)
task = Task(id="task_1", prompt="Print 'Hello, World!'")
trajectory = runner.run_episode(task, my_agent)

print(f"Reward: {trajectory.total_reward}")
print(f"Success: {trajectory.success}")
```

### Custom Environment

```python
from dataclasses import dataclass
from rlenv_dataclass_env import Env, DockerRuntimeConfig, Observation, StepResult
from rlenv_dataclass_env import load_jsonl, http_step

@dataclass
class MyCustomEnv(Env):
    name: str = "custom_env"
    max_turns: int = 5

    def __post_init__(self):
        self.runtime_fn = self._get_runtime
        self.dataset_fn = self._load_dataset
        self.reset_fn = self._reset
        self.step_fn = self._step
        super().__post_init__()

    def _get_runtime(self, task):
        return DockerRuntimeConfig(
            image="python:3.11",
            ports={"8000": 8000}
        )

    def _load_dataset(self):
        return load_jsonl("tasks.jsonl")

    def _reset(self, task, runtime):
        return Observation(content=task.prompt)

    def _step(self, action, runtime):
        return http_step(runtime.main_url, "/execute", action)
```

### Dynamic Per-Task Runtimes

```python
from rlenv_dataclass_env import dynamic_env, dynamic_docker_runtime

# Different Python version per task
env = dynamic_env(
    name="python_versions",
    runtime_fn=dynamic_docker_runtime(
        image_template="python:{python_version}",
        ports={"8000": 8000}
    ),
    dataset_path="tasks.jsonl"
)

# Task with metadata {"python_version": "3.11"} will use python:3.11
# Task with metadata {"python_version": "3.9"} will use python:3.9
```

### Docker Compose Environment

```python
from rlenv_dataclass_env import Env, DockerComposeRuntimeConfig, ServiceConfig

def get_runtime(task):
    return DockerComposeRuntimeConfig(
        services={
            "web": ServiceConfig(
                image="nginx:latest",
                ports={"8080": 80}
            ),
            "db": ServiceConfig(
                image="postgres:15",
                ports={"5432": 5432},
                environment={"POSTGRES_PASSWORD": "secret"}
            )
        },
        main_service="web"
    )

env = Env(
    name="web_app",
    runtime_fn=get_runtime,
    dataset_fn=lambda: load_jsonl("tasks.jsonl"),
    reset_fn=lambda t, r: Observation(content=t.prompt),
    step_fn=lambda a, r: http_step(r.main_url, "/api/step", a)
)
```

### Batch Processing

```python
from rlenv_dataclass_env import BatchConfig

runner = EpisodeRunner(env)

trajectories = runner.run_batch(
    agent_fn=my_agent,
    batch_config=BatchConfig(
        num_episodes=100,
        parallel=4,  # Run 4 episodes in parallel
        save_every=10
    )
)

# Calculate metrics
success_rate = sum(t.success for t in trajectories) / len(trajectories)
avg_reward = sum(t.total_reward for t in trajectories) / len(trajectories)
```

### FastAPI Server

```python
from rlenv_dataclass_env import create_server

# Create and run server
server = create_server(env, host="0.0.0.0", port=8000)
server.run()
```

Or use the convenience function:
```python
from rlenv_dataclass_env import serve_env

serve_env(env, port=8000)
```

API endpoints:
- `GET /` - Server info
- `GET /health` - Health check
- `GET /info` - Environment info
- `POST /episode` - Run single episode
- `POST /batch` - Run batch episodes
- `GET /trajectories` - List trajectories
- `GET /trajectories/{task_id}` - Get specific trajectory

## Architecture

### Core Components

1. **Types** (`types.py`): All dataclass type definitions
   - `Task`: Input task/prompt
   - `Observation`: Environment observations
   - `StepResult`: Result of taking a step
   - `Trajectory`: Complete episode trajectory
   - `RuntimeConfig`: Docker/Compose configurations

2. **Environment** (`env.py`): Environment definition
   - `Env`: Core dataclass for environments
   - Convenience constructors: `simple_env`, `compose_env`, etc.

3. **Runtime** (`runtime.py`): Container management
   - `RuntimeManager`: Handles Docker/Compose lifecycle
   - Automatic cleanup and health checking

4. **Runner** (`runner.py`): Episode execution
   - `EpisodeRunner`: Runs episodes with agents
   - Batch processing support
   - Trajectory collection

5. **Server** (`server.py`): HTTP API
   - `EnvServer`: FastAPI server for environments
   - RESTful endpoints for all operations

6. **Shortcuts** (`shortcuts.py`): Common patterns
   - HTTP communication helpers
   - Dataset loaders (JSONL, JSON, YAML)
   - Runtime builders
   - Scoring functions

## Dataset Format

Tasks are loaded from JSONL files where each line is a JSON object:

```json
{"id": "task_1", "prompt": "Write a function to sort a list", "metadata": {"difficulty": "easy"}}
{"id": "task_2", "prompt": "Implement binary search", "metadata": {"difficulty": "medium"}}
```

Required fields:
- `id`: Unique task identifier
- `prompt`: Task description/prompt

Optional fields:
- `metadata`: Additional task metadata
- `expected_output`: Expected solution (for evaluation)

## Examples

See `src/rlenv_dataclass_env/example.py` for complete examples including:

1. Simple one-liner environment
2. Web scraping environment
3. Dynamic Python version environment
4. ML pipeline with Jupyter + MLflow
5. Database environment with PostgreSQL
6. Code review environment
7. Environment with lifecycle hooks
8. Full usage example
9. Test environment (no Docker)

Run examples:
```bash
python -m rlenv_dataclass_env.example
```

## Testing

The framework is designed for easy testing:

```python
from rlenv_dataclass_env import Env, Task, Observation, StepResult

# Create test environment without Docker
def mock_step(action, runtime):
    return StepResult(
        observation=Observation(content=f"Result: {action}"),
        reward=1.0,
        done=True
    )

test_env = Env(
    name="test",
    step_fn=mock_step,
    dataset_fn=lambda: [Task(id="t1", prompt="Test")]
)
```

## Advanced Usage

### Lifecycle Hooks

```python
def on_ready(task, runtime):
    print(f"Runtime ready: {runtime.main_url}")

def on_end(trajectory, runtime):
    print(f"Episode complete: {len(trajectory.steps)} steps")

env = Env(
    name="monitored",
    on_ready=on_ready,
    on_end=on_end,
    ...
)
```

### Custom Scoring

```python
def custom_score(trajectory):
    # Score based on efficiency
    reward = trajectory.total_reward
    efficiency = 1.0 / max(len(trajectory.steps), 1)
    return reward * efficiency

env = Env(
    name="efficient",
    score_fn=custom_score,
    ...
)
```

### Runtime Context

Access runtime information during execution:

```python
def my_step(action, runtime):
    print(f"Main URL: {runtime.main_url}")
    print(f"Services: {runtime.service_urls}")
    print(f"Runtime ID: {runtime.runtime_id}")
    ...
```

## License

MIT License

## Contributing

Contributions welcome! This is a framework designed for forward deployed engineers working on LLM training environments.
