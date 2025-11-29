# RL Environment Framework - Mixin Composition

A complete RL environment framework using **Mixin Composition** for building flexible, reusable environments for LLM training.

## Overview

This framework allows you to build RL environments by composing reusable behavior modules (mixins):

- **Runtime Mixins**: Docker, Docker Compose, dynamic selection
- **Dataset Mixins**: JSONL, HuggingFace, generated tasks, CSV
- **Step Mixins**: HTTP API, code execution, conversation tracking
- **Scoring Mixins**: Binary, sparse, shaped, test-based rewards

## Architecture

```
BaseEnv (minimal base class)
    �
Mix in behaviors as needed
    �
Complete Environment
```

### Core Components

1. **types.py** - Type definitions (Task, Observation, StepResult, etc.)
2. **base.py** - Minimal base class with stub methods
3. **mixins/** - Reusable behavior modules
   - `runtime.py` - Runtime configurations
   - `dataset.py` - Task loading strategies
   - `step.py` - Interaction patterns
   - `scoring.py` - Reward computation
4. **runtime.py** - RuntimeManager for Docker/Compose lifecycle
5. **server.py** - FastAPI server for environments
6. **example.py** - Complete examples

## Quick Start

### Basic Example

```python
from rlenv_mixin_composition import (
    BaseEnv,
    DockerRuntimeMixin,
    JSONLDatasetMixin,
    CodeExecutionMixin,
    TestBasedRewardMixin,
)

class PythonCodeEnv(
    DockerRuntimeMixin,
    JSONLDatasetMixin,
    CodeExecutionMixin,
    TestBasedRewardMixin,
    BaseEnv,  # BaseEnv comes last
):
    name = "python_code"
    docker_image = "python:3.11"
    dataset_path = "tasks.jsonl"
```

### Multi-Language Example

```python
class MultiLangEnv(
    DynamicDockerRuntimeMixin,  # Dynamic runtime selection
    JSONLDatasetMixin,
    CodeExecutionMixin,
    BaseEnv,
):
    name = "multi_lang"

    # Map metadata key to Docker images
    image_mapping = {
        "python": "python:3.11",
        "javascript": "node:20",
        "rust": "rust:1.75",
    }
    runtime_key_field = "language"  # Task metadata field
```

### Web Testing Example

```python
class WebTestEnv(
    DynamicComposeRuntimeMixin,  # Docker Compose
    HuggingFaceDatasetMixin,
    HTTPStepMixin,
    MultiTurnConversationMixin,  # Track history
    BaseEnv,
):
    name = "web_testing"
    max_turns = 15

    compose_mapping = {
        "simple": "compose/simple.yml",
        "full_stack": "compose/full_stack.yml",
    }
    hf_dataset = "org/web_tasks"
```

## Available Mixins

### Runtime Mixins

- **DockerRuntimeMixin** - Simple Docker container
- **DynamicDockerRuntimeMixin** - Task-dependent Docker image
- **ComposeRuntimeMixin** - Docker Compose stack
- **DynamicComposeRuntimeMixin** - Task-dependent Compose file
- **HybridRuntimeMixin** - Choose Docker vs Compose based on complexity
- **ResourceScalingMixin** - Scale resources based on task

### Dataset Mixins

- **JSONLDatasetMixin** - Load from JSONL file
- **HuggingFaceDatasetMixin** - Load from HuggingFace
- **GeneratedDatasetMixin** - Generate synthetic tasks
- **CSVDatasetMixin** - Load from CSV
- **DirectoryDatasetMixin** - Load from directory of files
- **CombinedDatasetMixin** - Combine multiple sources
- **FilteredDatasetMixin** - Filter tasks

### Step Mixins

- **HTTPStepMixin** - Interact via HTTP API
- **CodeExecutionMixin** - Execute code in container
- **MultiTurnConversationMixin** - Track conversation history
- **ToolCallingMixin** - Support tool/function calling
- **FileSystemMixin** - File system operations
- **TestRunnerMixin** - Run test suites

### Scoring Mixins

- **BinaryRewardMixin** - Simple success/failure
- **SparseRewardMixin** - Only reward at completion
- **ShapedRewardMixin** - Intermediate progress rewards
- **TestBasedRewardMixin** - Reward per test passed
- **DenseRewardMixin** - Dense feedback signals
- **LevenshteinRewardMixin** - String similarity
- **TimeBasedRewardMixin** - Consider execution time
- **MultiObjectiveRewardMixin** - Multiple objectives
- **CompositeRewardMixin** - Combine multiple reward functions

## Usage

### Running an Environment Server

```python
from rlenv_mixin_composition import run_server
from rlenv_mixin_composition.example import PythonCodeEnv

env = PythonCodeEnv()
run_server(env, host="0.0.0.0", port=8000)
```

### Using RuntimeManager

```python
from rlenv_mixin_composition import RuntimeManager

with RuntimeManager() as runtime_mgr:
    env = PythonCodeEnv()

    for task in env.get_dataset():
        # Get runtime config
        config = env.get_runtime(task)

        # Start runtime
        runtime_ctx = runtime_mgr.start_runtime(task.id, config)

        # Reset environment
        obs = env.reset(task, runtime_ctx)

        # Run episode
        done = False
        while not done:
            action = get_action(obs)  # Your agent
            result = env.step(action, runtime_ctx)
            done = result.done

        # Cleanup
        runtime_mgr.stop_runtime(task.id)
```

### API Endpoints

The server provides:

- `POST /reset` - Reset with new task
- `POST /step/{session_id}` - Execute action
- `POST /rollout` - Collect full episode
- `POST /batch_rollout` - Collect multiple episodes
- `GET /episodes` - List episodes
- `GET /info` - Environment info

## Custom Behavior

### Override Methods

```python
class CustomEnv(
    DockerRuntimeMixin,
    JSONLDatasetMixin,
    CodeExecutionMixin,
    BaseEnv,
):
    def compute_reward(self, task, action, result):
        """Custom reward logic."""
        base = 1.0 if result.get("success") else 0.0
        efficiency = 1.0 - len(action) / 1000
        return base + efficiency

    def check_done(self, task, result):
        """Custom termination."""
        return result.get("success") or self._turn_count >= 10
```

### Custom Dataset Generation

```python
class MathEnv(BaseEnv, GeneratedDatasetMixin, ...):
    num_tasks = 1000

    def generate_task(self, index):
        """Generate synthetic math problem."""
        a, b = random.randint(1, 100), random.randint(1, 100)
        return Task(
            id=f"math_{index}",
            prompt=f"Calculate {a} + {b}",
            expected_output=str(a + b),
        )
```

## Task Format

### JSONL Example

```jsonl
{"id": "task1", "prompt": "Write a function to reverse a string", "metadata": {"difficulty": 3}}
{"id": "task2", "prompt": "Implement binary search", "metadata": {"difficulty": 5, "language": "python"}}
```

### Task Object

```python
@dataclass
class Task:
    id: str
    prompt: str
    metadata: Dict[str, Any] = {}
    expected_output: Optional[str] = None
    reference_solution: Optional[str] = None
    test_cases: List[Dict] = []
```

## Examples

See `src/rlenv_mixin_composition/example.py` for complete examples:

1. **PythonCodeEnv** - Simple Python execution
2. **MultiLangCodeEnv** - Multi-language support
3. **WebTestingEnv** - Web testing with Compose
4. **MathEnv** - Generated synthetic tasks
5. **AdaptiveCodeEnv** - Hybrid runtime selection
6. **CodeReviewEnv** - Conversational review
7. **CustomPythonEnv** - Custom behavior overrides

## Testing

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/

# Run example
python -m rlenv_mixin_composition.example
```

## Design Patterns

### Mixin Order

Order matters! BaseEnv should come **last** in the inheritance list:

```python
class MyEnv(
    SpecificMixin,    # Most specific first
    GeneralMixin,     # More general
    BaseEnv,          # BaseEnv comes last!
):
    pass
```

This ensures mixins override BaseEnv's stub methods properly via Python's MRO.

### Cooperative super()

Mixins use cooperative `super()` to chain behavior:

```python
class MultiTurnConversationMixin:
    def step(self, action, runtime):
        self._history.append(action)
        return super().step(action, runtime)  # Chain to next mixin
```

### Configuration via Class Attributes

Configure mixins via class attributes:

```python
class MyEnv(BaseEnv, DockerRuntimeMixin, ...):
    docker_image = "python:3.11"  # Configure mixin
    docker_memory = "4g"
```

## Benefits

1. **Reusability** - Write once, use in many environments
2. **Composability** - Mix and match behaviors
3. **Flexibility** - Override methods for custom behavior
4. **Testability** - Test mixins in isolation
5. **Clarity** - Clear separation of concerns

## License

MIT
