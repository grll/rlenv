# Usage Guide

This guide shows how to use the decorator-based RL environment framework.

## Basic Example

Here's a complete example of defining and using an environment:

```python
from rlenv_decorator_based import (
    env, runtime, dataset, reset, step, score,
    Task, Action, ActionType, Observation, StepResult,
    DockerRuntimeConfig, RuntimeContext, Trajectory
)

@env(name="simple_math", max_turns=3, description="Simple math environment")
class SimpleMathEnv:

    @runtime
    def get_runtime(self, task: Task):
        return DockerRuntimeConfig(image="python", tag="3.11-slim")

    @dataset
    def load_tasks(self):
        yield Task(id="1", prompt="What is 2+2?", metadata={})
        yield Task(id="2", prompt="What is 5*3?", metadata={})

    @reset
    def initialize(self, task: Task, runtime_ctx: RuntimeContext):
        return Observation(content=f"Question: {task.prompt}")

    @step
    def execute(self, action: Action, runtime_ctx: RuntimeContext):
        # Check the answer
        correct_answers = {"What is 2+2?": "4", "What is 5*3?": "15"}
        is_correct = action.content.strip() in correct_answers.values()

        return StepResult(
            observation=Observation(
                content="Correct!" if is_correct else "Incorrect"
            ),
            reward=1.0 if is_correct else 0.0,
            done=True,
            info={"correct": is_correct}
        )

    @score
    def evaluate(self, trajectory: Trajectory):
        return trajectory.total_reward
```

## Running an Episode

```python
from rlenv_decorator_based import get_environment, RuntimeManager

# Get the environment
env_def = get_environment("simple_math")
env = env_def.create_instance()

# Create a task
task = Task(id="test", prompt="What is 2+2?", metadata={})

# Set up runtime
runtime_manager = RuntimeManager()
runtime_config = env_def.runtime_method(env, task)
runtime_ctx = runtime_manager.create_runtime(runtime_config, task.id)

try:
    # Reset
    obs = env_def.reset_method(env, task, runtime_ctx)
    print(f"Observation: {obs.content}")

    # Take action
    action = Action(type=ActionType.SUBMIT, content="4")
    result = env_def.step_method(env, action, runtime_ctx)

    print(f"Result: {result.observation.content}")
    print(f"Reward: {result.reward}")
    print(f"Done: {result.done}")

finally:
    # Always cleanup
    runtime_manager.cleanup_runtime(runtime_ctx)
```

## Using the API Server

1. Start the server:
```bash
python main.py server --port 8000
```

2. Reset an environment:
```bash
curl -X POST http://localhost:8000/environments/code_execution/reset \
  -H "Content-Type: application/json" \
  -d '{
    "task_id": "task_001",
    "prompt": "Write a function to add two numbers",
    "metadata": {"language": "python"}
  }'
```

3. Take a step:
```bash
curl -X POST http://localhost:8000/environments/code_execution/step \
  -H "Content-Type: application/json" \
  -d '{
    "episode_id": "task_001-abc123",
    "action_type": "write",
    "content": "def add(a, b):\n    return a + b",
    "metadata": {"filename": "solution.py"}
  }'
```

## Advanced Features

### Adding Middleware

```python
def timing_middleware(step_func):
    import time
    def wrapper(self, action, runtime_ctx):
        start = time.time()
        result = step_func(self, action, runtime_ctx)
        duration = time.time() - start
        result.info["duration_ms"] = duration * 1000
        return result
    return wrapper

@middleware(timing_middleware)
@env(name="timed_env", max_turns=5)
class TimedEnv:
    # ... environment definition
    pass
```

### Lifecycle Hooks

```python
@env(name="env_with_hooks", max_turns=5)
class EnvWithHooks:

    @on_ready
    def setup(self, runtime_ctx: RuntimeContext):
        # Install dependencies when runtime is ready
        runtime_ctx.exec_command("pip install -r requirements.txt")

    @on_end
    def cleanup(self, trajectory: Trajectory):
        # Log results when episode ends
        print(f"Episode finished: {trajectory.success}")
        print(f"Total reward: {trajectory.total_reward}")
```

### Custom Validation

```python
@env(name="validated_env", max_turns=5)
class ValidatedEnv:

    @validator
    def validate_action(self, action: Action) -> bool:
        # Validate actions before execution
        if action.type == ActionType.EXECUTE:
            dangerous_commands = ["rm -rf", "dd if="]
            return not any(cmd in action.content for cmd in dangerous_commands)
        return True

    @step
    def execute(self, action: Action, runtime_ctx: RuntimeContext):
        # Validation happens automatically before this
        # ...
        pass
```

## Environment Discovery

```python
from rlenv_decorator_based import discover_environments

# Discover all environments in a package
num_found = discover_environments("my_custom_envs")
print(f"Found {num_found} environments")

# Discover from a directory
from pathlib import Path
num_found = discover_environments(Path("./envs"))
```

## Testing Environments

```python
def test_my_environment():
    from rlenv_decorator_based import get_registry

    registry = get_registry()
    env_def = registry.get("my_env")

    # Check environment is registered
    assert env_def is not None

    # Check metadata
    assert env_def.metadata.max_turns == 5

    # Validate all required methods
    env_def.validate()
```

## Best Practices

1. **Always cleanup runtimes**: Use try/finally blocks to ensure cleanup
2. **Use type hints**: Helps with IDE support and catching errors early
3. **Validate inputs**: Use @validator decorators for safety
4. **Add logging**: Use middleware for consistent logging
5. **Test in isolation**: Each environment should be independently testable
6. **Document tasks**: Include clear prompts and metadata
7. **Handle errors**: Gracefully handle runtime errors in step methods

## Common Patterns

### Multi-step Code Execution

```python
@step
def execute(self, action: Action, runtime_ctx: RuntimeContext):
    if action.type == ActionType.WRITE:
        # Write code to file
        runtime_ctx.write_file("/workspace/code.py", action.content)
        return StepResult(
            observation=Observation(content="Code written"),
            reward=0.1
        )

    elif action.type == ActionType.EXECUTE:
        # Run the code
        result = runtime_ctx.exec_command("python /workspace/code.py")
        return StepResult(
            observation=Observation(content=result["output"]),
            reward=0.5 if result["success"] else -0.1
        )

    elif action.type == ActionType.SUBMIT:
        # Final submission
        # ... run tests and evaluate
        return StepResult(
            observation=Observation(content="Submitted"),
            reward=1.0,
            done=True
        )
```

### Progressive Rewards

```python
@step
def execute(self, action: Action, runtime_ctx: RuntimeContext):
    # Track progress
    self.steps_completed = getattr(self, 'steps_completed', 0)

    # Execute action
    result = runtime_ctx.exec_command(action.content)

    # Progressive rewards
    reward = 0.0
    if result["success"]:
        self.steps_completed += 1
        reward = 0.2 * self.steps_completed

    return StepResult(
        observation=Observation(content=result["output"]),
        reward=reward,
        done=self.steps_completed >= 5
    )
```

## Troubleshooting

### ImportError when using decorators

Make sure you're importing from the correct module:
```python
# Correct
from rlenv_decorator_based.decorators import env, runtime, step

# May cause issues if there are naming conflicts
from rlenv_decorator_based import *
```

### Environment not found in registry

Ensure the module with the @env decorator is imported before accessing:
```python
# Import the module containing your environment
import my_envs.code_env

# Now it's registered
from rlenv_decorator_based import get_environment
env_def = get_environment("my_env")
```

### Runtime cleanup issues

Always use try/finally or context managers:
```python
runtime_manager = RuntimeManager()
runtime_ctx = runtime_manager.create_runtime(config, task.id)
try:
    # Use runtime
    pass
finally:
    runtime_manager.cleanup_runtime(runtime_ctx)
```
