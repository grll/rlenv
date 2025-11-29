# Quick Start Guide - Mixin Composition Framework

## Installation

```bash
cd /home/user/rlenv/08-mixin-composition
pip install -e .
```

## 5-Minute Tutorial

### Step 1: Create Your First Environment

```python
from rlenv_mixin_composition import (
    BaseEnv,
    DockerRuntimeMixin,
    GeneratedDatasetMixin,
    BinaryRewardMixin,
    Task,
)

class MyFirstEnv(
    DockerRuntimeMixin,      # Run in Docker
    GeneratedDatasetMixin,   # Generate tasks
    BinaryRewardMixin,       # Simple 0/1 rewards
    BaseEnv,                 # Base class (always last!)
):
    name = "my_first_env"
    docker_image = "python:3.11"
    num_tasks = 10

    def generate_task(self, index):
        """Generate a task."""
        return Task(
            id=f"task_{index}",
            prompt=f"Solve problem {index}",
        )

# Use it
env = MyFirstEnv()
for task in env.get_dataset():
    print(f"{task.id}: {task.prompt}")
```

### Step 2: Load Tasks from a File

```python
from rlenv_mixin_composition import (
    BaseEnv,
    DockerRuntimeMixin,
    JSONLDatasetMixin,
    TestBasedRewardMixin,
)

class CodeEnv(
    DockerRuntimeMixin,
    JSONLDatasetMixin,
    TestBasedRewardMixin,
    BaseEnv,
):
    name = "code_env"
    docker_image = "python:3.11"
    dataset_path = "examples/python_tasks.jsonl"

env = CodeEnv()
```

### Step 3: Add Dynamic Runtime Selection

```python
from rlenv_mixin_composition import (
    BaseEnv,
    DynamicDockerRuntimeMixin,
    JSONLDatasetMixin,
)

class MultiLangEnv(
    DynamicDockerRuntimeMixin,
    JSONLDatasetMixin,
    BaseEnv,
):
    name = "multi_lang"

    # Map task metadata to Docker images
    image_mapping = {
        "python": "python:3.11",
        "javascript": "node:20",
        "rust": "rust:1.75",
    }
    runtime_key_field = "language"  # Task metadata field

    dataset_path = "examples/multilang_tasks.jsonl"
```

### Step 4: Run as a Server

```python
from rlenv_mixin_composition import run_server

env = MultiLangEnv()
run_server(env, host="0.0.0.0", port=8000)
```

Then:
```bash
curl -X POST http://localhost:8000/reset
curl -X POST http://localhost:8000/step/{session_id} \
  -H "Content-Type: application/json" \
  -d '{"action": "print('Hello')"}'
```

### Step 5: Customize Behavior

```python
class CustomEnv(
    DockerRuntimeMixin,
    JSONLDatasetMixin,
    BaseEnv,
):
    name = "custom"
    docker_image = "python:3.11"
    dataset_path = "tasks.jsonl"

    def compute_reward(self, task, action, result):
        """Custom reward logic."""
        base = 1.0 if result.get("success") else 0.0

        # Add efficiency bonus
        code_length = len(action)
        efficiency = max(0, 1.0 - code_length / 1000)

        return base + efficiency * 0.5

    def check_done(self, task, result):
        """Custom termination."""
        # Done if successful OR max turns reached
        return result.get("success", False) or self._turn_count >= 10
```

## Common Patterns

### Pattern 1: Code Execution Environment

```python
from rlenv_mixin_composition import (
    BaseEnv, DockerRuntimeMixin, JSONLDatasetMixin,
    CodeExecutionMixin, TestBasedRewardMixin
)

class CodeExecEnv(
    DockerRuntimeMixin,
    JSONLDatasetMixin,
    CodeExecutionMixin,      # Execute code
    TestBasedRewardMixin,     # Reward per test
    BaseEnv,
):
    docker_image = "python:3.11"
    dataset_path = "coding_tasks.jsonl"
    code_timeout = 30
```

### Pattern 2: Conversational Environment

```python
from rlenv_mixin_composition import (
    BaseEnv, DockerRuntimeMixin, JSONLDatasetMixin,
    HTTPStepMixin, MultiTurnConversationMixin,
    ShapedRewardMixin
)

class ChatEnv(
    DockerRuntimeMixin,
    JSONLDatasetMixin,
    HTTPStepMixin,                 # HTTP API
    MultiTurnConversationMixin,    # Track history
    ShapedRewardMixin,             # Shaped rewards
    BaseEnv,
):
    max_turns = 20
    step_endpoint = "/chat"
```

### Pattern 3: Web Testing Environment

```python
from rlenv_mixin_composition import (
    BaseEnv, DynamicComposeRuntimeMixin,
    JSONLDatasetMixin, HTTPStepMixin
)

class WebTestEnv(
    DynamicComposeRuntimeMixin,    # Docker Compose
    JSONLDatasetMixin,
    HTTPStepMixin,
    BaseEnv,
):
    compose_mapping = {
        "simple": "compose/simple.yml",
        "full": "compose/full_stack.yml",
    }
    compose_key_field = "stack_type"
```

## Available Mixins

### Runtime (6 mixins)
- `DockerRuntimeMixin` - Simple Docker
- `DynamicDockerRuntimeMixin` - Task-dependent Docker
- `ComposeRuntimeMixin` - Docker Compose
- `DynamicComposeRuntimeMixin` - Task-dependent Compose
- `HybridRuntimeMixin` - Choose Docker vs Compose
- `ResourceScalingMixin` - Scale resources

### Dataset (7 mixins)
- `JSONLDatasetMixin` - JSONL files
- `HuggingFaceDatasetMixin` - HuggingFace datasets
- `GeneratedDatasetMixin` - Synthetic generation
- `CSVDatasetMixin` - CSV files
- `DirectoryDatasetMixin` - Directory of files
- `CombinedDatasetMixin` - Multiple sources
- `FilteredDatasetMixin` - Filter tasks

### Step (6 mixins)
- `HTTPStepMixin` - HTTP API
- `CodeExecutionMixin` - Code execution
- `MultiTurnConversationMixin` - Conversation tracking
- `ToolCallingMixin` - Tool/function calling
- `FileSystemMixin` - File operations
- `TestRunnerMixin` - Test execution

### Scoring (10 mixins)
- `BinaryRewardMixin` - 0/1 rewards
- `SparseRewardMixin` - Only at completion
- `ShapedRewardMixin` - Progress rewards
- `TestBasedRewardMixin` - Per-test rewards
- `DenseRewardMixin` - Dense feedback
- `MultiObjectiveRewardMixin` - Multiple objectives
- `LevenshteinRewardMixin` - String similarity
- `TimeBasedRewardMixin` - Time penalties
- `HumanFeedbackRewardMixin` - Human feedback
- `CompositeRewardMixin` - Combine functions

## Examples

Run the demo:
```bash
cd examples
python demo.py
```

Run example environments:
```bash
python -m rlenv_mixin_composition examples
```

Start a server:
```bash
python -m rlenv_mixin_composition serve math --port 8000
```

## Task File Formats

### JSONL Format
```jsonl
{"id": "task1", "prompt": "Write a function", "metadata": {"difficulty": 3}}
{"id": "task2", "prompt": "Implement algorithm", "metadata": {"language": "python"}}
```

### CSV Format
```csv
id,prompt,difficulty,category
task1,Write a function,3,algorithms
task2,Implement sorting,5,algorithms
```

## Next Steps

1. Check `examples/` for complete working examples
2. Read `README.md` for full documentation
3. See `IMPLEMENTATION_SUMMARY.md` for architecture details
4. Run tests: `pytest tests/`
5. Build your own environments!

## Tips

1. **Mixin Order**: Always put `BaseEnv` last!
2. **Configuration**: Use class attributes, not `__init__`
3. **Override**: Override methods for custom behavior
4. **Compose**: Mix and match to create new environments
5. **Test**: Test mixins individually before composing

## Getting Help

- See complete examples in `src/rlenv_mixin_composition/example.py`
- Check tests in `tests/test_mixins.py`
- Read inline documentation in source files

Happy environment building! 🚀
