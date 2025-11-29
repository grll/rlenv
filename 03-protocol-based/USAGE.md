# Usage Guide - Protocol-Based RL Environment Framework

This guide shows you how to use the protocol-based RL environment framework.

## Table of Contents

1. [Quick Start](#quick-start)
2. [Creating Your First Environment](#creating-your-first-environment)
3. [Running Episodes](#running-episodes)
4. [Using the HTTP Server](#using-the-http-server)
5. [Runtime Configuration](#runtime-configuration)
6. [Advanced Usage](#advanced-usage)

## Quick Start

### Installation

```bash
cd /home/user/rlenv/03-protocol-based
uv pip install -e .
```

### Run Demo

```bash
# Run protocol checking demos
python demo.py

# Run example demos
python -m rlenv_protocol_based.example
```

### Run Tests

```bash
uv pip install -e ".[dev]"
pytest tests/
```

## Creating Your First Environment

The beauty of the protocol-based approach is **no inheritance required**. Just implement the necessary methods:

```python
from rlenv_protocol_based import (
    Task, Observation, StepResult,
    RuntimeContext, LocalRuntimeConfig,
    Environment
)
from typing import Iterator

class MyFirstEnv:
    """My first RL environment - no inheritance!"""

    # Required attributes
    name = "my_first_env"
    max_turns = 10

    def __init__(self):
        self.tasks = [
            Task(id="task1", description="First task"),
            Task(id="task2", description="Second task"),
        ]

    # 1. Provide runtime configuration
    def get_runtime(self, task: Task):
        """Return runtime config for the task."""
        return LocalRuntimeConfig(
            working_dir="/tmp",
            environment={"TASK_ID": task.id}
        )

    # 2. Provide dataset of tasks
    def get_dataset(self) -> Iterator[Task]:
        """Return iterator of tasks."""
        return iter(self.tasks)

    # 3. Reset environment with task
    def reset(self, task: Task, runtime: RuntimeContext) -> Observation:
        """Initialize episode with task."""
        return Observation(
            output=f"Environment ready for: {task.description}",
            metadata={"task_id": task.id},
            done=False
        )

    # 4. Execute actions
    def step(self, action: str, runtime: RuntimeContext) -> StepResult:
        """Execute action and return result."""
        # Your logic here
        observation = Observation(
            output=f"Executed: {action}",
            metadata={"action": action},
            done="exit" in action.lower()
        )

        return StepResult(
            observation=observation,
            reward=1.0,
            done=observation.done,
            truncated=False,
            info={}
        )

    # 5. Score trajectory
    def score(self, trajectory) -> float:
        """Score the complete trajectory."""
        if not trajectory.steps:
            return 0.0

        # Example: reward based on number of steps
        return len(trajectory.steps) / self.max_turns

# That's it! It works because it implements the protocol
env = MyFirstEnv()
assert isinstance(env, Environment)  # True!

# Validate it
from rlenv_protocol_based import validate_environment
validate_environment(env)  # Passes!
```

## Running Episodes

### Using EpisodeRunner

```python
from rlenv_protocol_based import EpisodeRunner

# Create runner - works with ANY Environment protocol implementer
runner = EpisodeRunner(env)

# Define an agent function
def my_agent(observation, turn):
    """Agent takes observation and turn number, returns action."""
    if turn == 0:
        return "initialize"
    elif "error" in observation.output.lower():
        return "retry"
    else:
        return "continue"

# Run a single episode
task = Task(id="demo", description="Demo task")
trajectory = runner.run_episode(task, my_agent)

print(f"Episode completed!")
print(f"Steps: {len(trajectory.steps)}")
print(f"Final reward: {trajectory.final_reward}")

# Run multiple episodes
trajectories = runner.collect_trajectories(
    my_agent,
    num_episodes=5,
    max_turns=10
)

print(f"Collected {len(trajectories)} trajectories")
```

### Using BatchRunner

```python
from rlenv_protocol_based import BatchRunner
from rlenv_protocol_based.example import BashEnv, SimpleDockerEnv

# Run multiple environments in batch
envs = [BashEnv(), SimpleDockerEnv()]
batch_runner = BatchRunner(envs)

results = batch_runner.collect_trajectories(
    my_agent,
    episodes_per_env=3
)

# Results is dict mapping env name to trajectories
for env_name, trajectories in results.items():
    print(f"{env_name}: {len(trajectories)} trajectories")
```

## Using the HTTP Server

### Start Server

```python
# demo_server.py
from rlenv_protocol_based import create_server

env = MyFirstEnv()
app = create_server(env)

# Run with: uvicorn demo_server:app --reload
```

Or use the provided demo server:

```bash
python demo_server.py
```

### API Usage

```python
import httpx

# 1. Reset episode
response = httpx.post("http://localhost:8000/episodes/reset", json={
    "description": "My task",
    "metadata": {"key": "value"}
})
episode_id = response.json()["episode_id"]

# 2. Take steps
for i in range(5):
    response = httpx.post(
        f"http://localhost:8000/episodes/{episode_id}/step",
        json={"action": f"step_{i}"}
    )
    result = response.json()
    print(f"Turn {i}: {result['observation']['output']}")

    if result["done"]:
        break

# 3. Get trajectory
response = httpx.get(f"http://localhost:8000/episodes/{episode_id}/trajectory")
trajectory = response.json()
print(f"Final reward: {trajectory['final_reward']}")

# 4. Cleanup
httpx.delete(f"http://localhost:8000/episodes/{episode_id}")
```

### Interactive API Docs

Visit `http://localhost:8000/docs` for interactive Swagger UI.

## Runtime Configuration

### Local Runtime

```python
from rlenv_protocol_based import LocalRuntimeConfig

def get_runtime(self, task: Task):
    return LocalRuntimeConfig(
        working_dir="/tmp",
        environment={
            "TASK_ID": task.id,
            "DEBUG": "1"
        }
    )
```

### Docker Runtime

```python
from rlenv_protocol_based import DockerRuntimeConfig

def get_runtime(self, task: Task):
    return DockerRuntimeConfig(
        image="python:3.11-slim",
        ports={"8080": "80"},
        environment={
            "PYTHONUNBUFFERED": "1",
            "TASK_ID": task.id
        },
        volumes={
            "/host/data": "/container/data"
        },
        command="python app.py"
    )
```

### Docker Compose Runtime

```python
from rlenv_protocol_based import DockerComposeRuntimeConfig, ServiceConfig

def get_runtime(self, task: Task):
    return DockerComposeRuntimeConfig(
        services={
            "app": ServiceConfig(
                image="myapp:latest",
                ports={"8080": "8000"},
                environment={"DATABASE_URL": "postgresql://db:5432/mydb"},
                volumes={"/host/code": "/app/code"}
            ),
            "db": ServiceConfig(
                image="postgres:15",
                environment={
                    "POSTGRES_PASSWORD": "password",
                    "POSTGRES_DB": "mydb"
                }
            ),
            "redis": ServiceConfig(
                image="redis:alpine",
                ports={"6379": "6379"}
            )
        },
        networks={
            "app_network": {"driver": "bridge"}
        }
    )
```

## Advanced Usage

### Protocol Inspection

```python
from rlenv_protocol_based import get_protocol_info

env = MyFirstEnv()
info = get_protocol_info(env)

print("Implements:")
for protocol, status in info["implements"].items():
    print(f"  {protocol}: {status}")

print("\nMethods:")
for method, has_it in info["methods"].items():
    print(f"  {method}: {has_it}")
```

### Custom Protocol Validation

```python
from rlenv_protocol_based import (
    validate_runtime_provider,
    validate_dataset_provider,
    validate_resettable,
    validate_steppable,
    validate_scorable,
    ProtocolValidationError
)

try:
    validate_environment(env)
    print("✓ Environment is valid")
except ProtocolValidationError as e:
    print(f"✗ Validation failed: {e}")
```

### Mixing Protocols

You don't need to implement all protocols - just the ones you need:

```python
from rlenv_protocol_based import Resettable, Steppable

class MinimalEnv:
    """Only implements reset and step."""

    def reset(self, task, runtime):
        return Observation(output="Ready", done=False)

    def step(self, action, runtime):
        obs = Observation(output="Done", done=True)
        return StepResult(observation=obs)

env = MinimalEnv()
assert isinstance(env, Resettable)  # True
assert isinstance(env, Steppable)   # True
```

### Command Execution in Runtime

```python
from rlenv_protocol_based import RuntimeManager

runtime_manager = RuntimeManager()

# Create runtime
config = env.get_runtime(task)
runtime = runtime_manager.create_runtime(config, task.id)

# Execute commands
stdout, stderr, returncode = runtime_manager.execute_command(
    runtime,
    "ls -la",
    timeout=10
)

print(f"Output: {stdout}")
print(f"Return code: {returncode}")

# Cleanup
runtime_manager.cleanup_runtime(runtime)
```

### Custom Agent Implementations

```python
# Simple scripted agent
def scripted_agent(obs, turn):
    actions = ["init", "process", "finalize", "exit"]
    return actions[min(turn, len(actions) - 1)]

# LLM-based agent
def llm_agent(obs, turn):
    prompt = f"Given observation: {obs.output}, what action should we take?"
    action = call_llm(prompt)  # Your LLM call
    return action

# Interactive agent (for debugging)
from rlenv_protocol_based import interactive_agent
trajectory = runner.run_episode(task, interactive_agent)
```

### Trajectory Analysis

```python
# Collect trajectories
trajectories = runner.collect_trajectories(agent_fn, num_episodes=100)

# Analyze
total_reward = sum(t.final_reward for t in trajectories)
avg_steps = sum(len(t.steps) for t in trajectories) / len(trajectories)
success_rate = sum(1 for t in trajectories if t.final_reward > 0.5) / len(trajectories)

print(f"Total reward: {total_reward}")
print(f"Average steps: {avg_steps:.2f}")
print(f"Success rate: {success_rate:.2%}")

# Export for training
import json

trajectory_data = [
    {
        "task_id": t.task.id,
        "steps": [
            {"action": a.content, "observation": o.output}
            for a, o in t.steps
        ],
        "reward": t.final_reward
    }
    for t in trajectories
]

with open("trajectories.json", "w") as f:
    json.dump(trajectory_data, f, indent=2)
```

### Testing Your Environment

```python
import pytest
from rlenv_protocol_based import Environment, validate_environment

def test_my_env_implements_protocol():
    env = MyFirstEnv()
    assert isinstance(env, Environment)

def test_my_env_validates():
    env = MyFirstEnv()
    validate_environment(env)  # Should not raise

def test_my_env_dataset():
    env = MyFirstEnv()
    tasks = list(env.get_dataset())
    assert len(tasks) > 0
    assert all(isinstance(t, Task) for t in tasks)

def test_my_env_runtime():
    env = MyFirstEnv()
    task = Task(id="test", description="Test")
    config = env.get_runtime(task)
    assert config is not None
```

## Examples

See the `example.py` file for complete working examples:

- `BashEnv` - Local bash command execution
- `WebTestEnv` - Docker Compose with app + database
- `SimpleDockerEnv` - Single Docker container

Run examples:

```bash
python -m rlenv_protocol_based.example
```

## Troubleshooting

### Environment doesn't implement protocol

```python
from rlenv_protocol_based import get_protocol_info

env = MyEnv()
info = get_protocol_info(env)

# Check what's missing
for protocol, status in info["implements"].items():
    if not status:
        print(f"Missing: {protocol}")

for method, has_it in info["methods"].items():
    if not has_it:
        print(f"Missing method: {method}")
```

### Runtime creation fails

- Check Docker is installed and running: `docker --version`
- Check Docker Compose is installed: `docker-compose --version`
- Verify image exists: `docker pull <image>`
- Check port availability: `lsof -i :<port>`

### Episode execution hangs

- Check timeout settings in RuntimeManager
- Verify command syntax is correct
- Test command manually: `docker exec <container> <command>`

## Next Steps

- Check out `demo.py` for interactive demonstrations
- Run tests with `pytest tests/`
- Read the source code in `src/rlenv_protocol_based/`
- Adapt for your specific RL use case

## Support

This is a reference implementation. Feel free to extend and customize for your needs!
