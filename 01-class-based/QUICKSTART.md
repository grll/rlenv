# Quick Start Guide

## Installation

```bash
cd /home/user/rlenv/01-class-based
uv pip install -e .
```

## 30-Second Example

```python
from rlenv_class_based import BaseEnv, Task, Observation, StepResult, DockerRuntimeConfig

class MyEnv(BaseEnv):
    def get_runtime(self, task):
        return DockerRuntimeConfig(image="python:3.11", ports={8080: 8080})

    def get_dataset(self):
        yield Task(id="1", prompt="Write hello world")

    def reset(self, task, runtime):
        return Observation(content=task.prompt)

    def step(self, action, runtime):
        # Execute in runtime and return result
        return StepResult(
            observation=Observation(content="Output here"),
            done=True,
            reward=1.0
        )

    def score(self, trajectory):
        return trajectory.total_reward()
```

## Run Example

```bash
# See demo in action (simulated, no Docker needed)
python main.py

# Run the CodeExecutionEnv example
python -m rlenv_class_based.example
```

## Deploy as Server

```python
from rlenv_class_based import create_server
from my_env import MyEnv

app = create_server(MyEnv)
# Run with: uvicorn module:app --host 0.0.0.0 --port 8000
```

## Use Remote Client

```python
from rlenv_class_based import RemoteEnvClient, Task

client = RemoteEnvClient("http://localhost:8000")

# Reset
task = Task(id="1", prompt="Hello")
obs, ctx = client.reset(task)

# Step
result = client.step("my action", task.id)

# Get trajectory
trajectory = client.get_trajectory(task.id)
score = client.score_trajectory(trajectory)
```

## Files Overview

| File | Purpose | Lines |
|------|---------|-------|
| `types.py` | Type definitions (Task, Observation, StepResult, etc.) | 283 |
| `base.py` | Abstract BaseEnv class | 255 |
| `runtime.py` | RuntimeManager for Docker/Compose/Local | 415 |
| `server.py` | FastAPI server generation | 312 |
| `client.py` | HTTP client | 250 |
| `example.py` | CodeExecutionEnv example | 524 |
| `__init__.py` | Package exports | 98 |
| `main.py` | Demo script | 338 |

## Key Concepts

### 1. Dynamic Runtime Selection

```python
def get_runtime(self, task):
    # Choose runtime based on task metadata
    if task.metadata["language"] == "python":
        return DockerRuntimeConfig(image="python:3.11")
    elif task.metadata["language"] == "node":
        return DockerRuntimeConfig(image="node:20")
```

### 2. Multi-Turn Episodes

```python
# Reset starts episode
obs = env.reset(task, runtime_ctx)

# Multiple steps
for i in range(max_steps):
    action = agent.get_action(obs)
    result = env.step(action, runtime_ctx)
    if result.done:
        break
    obs = result.observation
```

### 3. Trajectory Collection

```python
trajectory = Trajectory(task=task, initial_observation=obs)

for action in actions:
    result = env.step(action, runtime_ctx)
    trajectory.add_step(action, result)

# Score for training
score = env.score(trajectory)
```

## Next Steps

1. Read [README.md](README.md) for comprehensive documentation
2. Check [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md) for architecture details
3. Study `example.py` for a complete implementation
4. Implement your own environment by subclassing `BaseEnv`

## Common Patterns

### Pattern: Docker Runtime with Volumes

```python
DockerRuntimeConfig(
    image="python:3.11",
    ports={8080: 8080},
    volumes={
        "/host/code": {"bind": "/workspace", "mode": "rw"}
    },
    environment={"DEBUG": "1"}
)
```

### Pattern: Docker Compose Runtime

```python
DockerComposeRuntimeConfig(
    compose_file_content="""
version: '3.8'
services:
  app:
    image: python:3.11
    ports: ["8080:8080"]
  db:
    image: postgres:15
    """,
    service_name="app"
)
```

### Pattern: Testing Without Docker

```python
from rlenv_class_based.types import RuntimeContext

# Mock runtime for testing
runtime_ctx = RuntimeContext(
    task_id="test",
    runtime_type="docker",
    container_id="mock",
    main_url="http://localhost:8080"
)

env = MyEnv()
obs = env.reset(task, runtime_ctx)
result = env.step("action", runtime_ctx)
```

## Help

- Issues? Check the error messages - they're descriptive
- Need inspiration? Look at `CodeExecutionEnv` in `example.py`
- Want to extend? All classes are well-documented with docstrings
