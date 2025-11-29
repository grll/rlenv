# Quick Start Guide - Functional RL Environment Framework

## Complete Structure

```
/home/user/rlenv/10-dsl-based/
├── src/rlenv_functional/
│   ├── __init__.py          # Public API exports
│   ├── types.py             # Immutable type definitions (174 lines)
│   ├── env.py               # Environment creation (241 lines)
│   ├── runtime.py           # Runtime management (410 lines)
│   ├── runner.py            # Episode execution (411 lines)
│   ├── combinators.py       # Function utilities (393 lines)
│   └── example.py           # Complete examples (387 lines)
├── tests/
│   └── test_functional_env.py  # Comprehensive tests
├── demo.py                  # Working demo script
├── README.md                # Full documentation
├── QUICKSTART.md            # This file
└── pyproject.toml           # Dependencies
```

**Total: ~2,200 lines of complete, working code**

## 5-Minute Tutorial

### 1. Basic Environment

```python
from src.rlenv_functional import (
    create_env,
    run_episode,
    Task,
    Observation,
    StepResult,
    EnvState,
    LocalRuntimeConfig,
)

# Define the 4 required functions
def my_runtime(task):
    import tempfile
    return LocalRuntimeConfig(working_dir=tempfile.mkdtemp())

def my_dataset():
    yield Task(id="1", prompt="What is 2+2?", expected_output="4")

def my_reset(task, runtime):
    return Observation(content=f"Q: {task.prompt}")

def my_step(action, runtime, state):
    correct = action == state.data.get("expected")
    new_state = state.next_turn(action)
    return StepResult(
        Observation("Correct!" if correct else "Wrong"),
        reward=1.0 if correct else 0.0,
        done=correct
    ), new_state

# Create environment
env = create_env(
    name="quiz",
    runtime_fn=my_runtime,
    dataset_fn=my_dataset,
    reset_fn=my_reset,
    step_fn=my_step,
)
```

### 2. Run an Episode

```python
# Define a policy
def my_policy(obs, state):
    return "4"  # Always answer 4

# Run episode
task = next(env.dataset_fn())

# Manual episode (for custom state initialization)
from src.rlenv_functional.runtime import create_runtime

runtime_config = env.runtime_fn(task)
runtime_ctx, cleanup = create_runtime(runtime_config)

try:
    state = EnvState().with_data(expected="4")
    obs = env.reset_fn(task, runtime_ctx)

    action = my_policy(obs, state)
    result, new_state = env.step_fn(action, runtime_ctx, state)

    print(f"Reward: {result.reward}")
    print(f"Done: {result.done}")
finally:
    cleanup()
```

### 3. Key Concepts

#### Immutable State
```python
state1 = EnvState()
state2 = state1.next_turn("action1")
state3 = state2.with_data(key="value")

# state1, state2, state3 are all independent!
```

#### Function Composition
```python
from src.rlenv_functional.combinators import pipe, compose

# Pipe: left to right
result = pipe(5, lambda x: x * 2, lambda x: x + 1)  # 11

# Compose: right to left
f = compose(lambda x: x + 1, lambda x: x * 2)
result = f(5)  # 11
```

#### Runtime Types
```python
# Local
LocalRuntimeConfig(working_dir="/tmp/workspace")

# Docker
DockerRuntimeConfig(
    image="python:3.11",
    environment={"KEY": "value"},
    volumes={"/host": "/container"}
)

# Docker Compose
DockerComposeRuntimeConfig(
    compose_file="docker-compose.yml",
    service_name="app"
)
```

## Complete Example - Code Execution

See `/home/user/rlenv/10-dsl-based/src/rlenv_functional/example.py` for a full working code execution environment with:
- Code writing
- Test execution
- Multi-turn interaction
- Reward shaping

## Running the Demo

```bash
# Run the demo
python demo.py

# Expected output:
# - Math QA episodes
# - Function composition examples
# - Trajectory collection
# - Immutability demonstration
```

## Type Reference

### Core Types

```python
@dataclass(frozen=True)
class Task:
    id: str
    prompt: str
    metadata: dict = field(default_factory=dict)
    expected_output: str | None = None

@dataclass(frozen=True)
class Observation:
    content: str
    metadata: dict = field(default_factory=dict)

@dataclass(frozen=True)
class StepResult:
    observation: Observation
    reward: float
    done: bool
    info: dict = field(default_factory=dict)

@dataclass(frozen=True)
class EnvState:
    turn: int = 0
    history: tuple = ()
    data: dict = field(default_factory=dict)

    def next_turn(self, action: str) -> "EnvState"
    def with_data(self, **kwargs) -> "EnvState"

@dataclass(frozen=True)
class Trajectory:
    task: Task
    steps: tuple[Step, ...]
    final_score: float = 0.0
    metadata: dict = field(default_factory=dict)
```

### Function Types

```python
RuntimeFn = Callable[[Task], RuntimeConfig]
DatasetFn = Callable[[], Iterator[Task]]
ResetFn = Callable[[Task, RuntimeContext], Observation]
StepFn = Callable[[str, RuntimeContext, EnvState], tuple[StepResult, EnvState]]
ScoreFn = Callable[[Trajectory], float]
PolicyFn = Callable[[Observation, EnvState], str]
```

## Function Combinators

```python
from src.rlenv_functional.combinators import (
    with_retry,      # Add retry logic
    with_timeout,    # Add timeout
    with_logging,    # Add logging
    with_cache,      # Add memoization
    compose,         # Compose functions
    pipe,            # Pipe values
    partial,         # Partial application
    curry,           # Currying
    tap,             # Side effects in pipes
)

# Examples
robust_fn = with_retry(flaky_fn, max_retries=3)
fast_fn = with_timeout(slow_fn, seconds=10)
logged_fn = with_logging(my_fn)
```

## Best Practices

### 1. Keep Functions Pure
```python
# Good: Pure function
def step_fn(action, runtime, state):
    new_state = state.next_turn(action)
    return StepResult(...), new_state

# Bad: Mutation
def step_fn(action, runtime, state):
    state.turn += 1  # Error: frozen dataclass!
```

### 2. Use State for Episode Data
```python
# Store episode-specific data in EnvState.data
def reset_fn(task, runtime):
    # Can't pass task to step_fn, so use state.data
    return Observation(...).with_metadata(task_id=task.id)

def step_fn(action, runtime, state):
    # Access via state.data (injected before episode)
    expected = state.data.get("expected_output")
```

### 3. Compose Small Functions
```python
# Build complex behavior from simple functions
validate = lambda x: x if x > 0 else 0
normalize = lambda x: x / 100
clip = lambda x: min(max(x, 0), 1)

process_reward = compose(clip, normalize, validate)
```

## Testing

Run the demo to see it in action:
```bash
python demo.py
```

Expected output shows:
- ✓ Math QA environment working
- ✓ Function composition working
- ✓ Trajectory collection working
- ✓ Immutability working

## Next Steps

1. Explore `/home/user/rlenv/10-dsl-based/src/rlenv_functional/example.py` for complete examples
2. Read docstrings in each module for detailed API docs
3. Modify `demo.py` to experiment with your own environments
4. Create your own environment for your specific use case

## Key Files

- **types.py**: Start here to understand the data model
- **env.py**: See how environments are composed
- **runner.py**: See how episodes are executed
- **example.py**: See complete working examples
- **demo.py**: Run this to see everything in action

## Architecture Philosophy

This framework uses **pure functional programming**:
- ✓ No classes (only data structures with function references)
- ✓ No mutation (all data is immutable)
- ✓ No side effects (except I/O)
- ✓ Composable (build complex from simple)
- ✓ Testable (pure functions are easy to test)

Compare to OOP:
```python
# OOP: Mutation and hidden state
env = Environment()
env.reset()  # Mutates internal state
obs, reward, done = env.step(action)  # Mutates internal state

# Functional: Explicit state
state = EnvState()
obs = reset_fn(task, runtime)
result, new_state = step_fn(action, runtime, state)  # Returns new state
```

## Support

For issues or questions:
1. Check the docstrings in each module
2. Read the examples in `example.py`
3. Run `demo.py` to see working code
4. Read the comprehensive tests in `tests/test_functional_env.py`
