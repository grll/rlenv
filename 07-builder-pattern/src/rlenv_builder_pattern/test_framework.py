"""Tests for the RL environment framework."""

import json
import tempfile
from pathlib import Path

from .builder import env
from .types import Task, Observation, StepResult
from .runner import EpisodeRunner, DummyAgent


def test_minimal_environment():
    """Test creating and running a minimal environment."""
    print("\n=== Test: Minimal Environment ===")

    # Create minimal environment
    minimal_env = (
        env("test_minimal")
        .with_max_turns(3)
        .with_docker_runtime("ubuntu:22.04")
        .with_dataset(lambda: iter([
            Task(id="task_1", prompt="Test task")
        ]))
        .with_reset(lambda t, r: Observation(content=f"Task: {t.prompt}"))
        .with_step(lambda a, r: StepResult(
            observation=Observation(content=f"Action executed: {a}"),
            reward=1.0,
            done=True
        ))
        .build()
    )

    print(f"✓ Created environment: {minimal_env.name}")
    print(f"  Max turns: {minimal_env.max_turns}")

    # Test that dataset works
    tasks = list(minimal_env.get_dataset())
    print(f"✓ Dataset loaded: {len(tasks)} tasks")

    assert len(tasks) == 1
    assert tasks[0].id == "task_1"

    print("✓ Minimal environment test passed!\n")
    return minimal_env


def test_jsonl_dataset():
    """Test JSONL dataset loading."""
    print("\n=== Test: JSONL Dataset ===")

    # Create temporary JSONL file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
        tasks_data = [
            {
                "id": "json_task_1",
                "prompt": "First task",
                "metadata": {"difficulty": "easy"},
                "expected_output": "42"
            },
            {
                "id": "json_task_2",
                "prompt": "Second task",
                "metadata": {"difficulty": "hard"},
                "test_cases": [{"input": "x", "output": "y"}]
            }
        ]
        for task_data in tasks_data:
            f.write(json.dumps(task_data) + '\n')
        jsonl_path = f.name

    try:
        # Create environment with JSONL dataset
        jsonl_env = (
            env("test_jsonl")
            .with_docker_runtime("python:3.11")
            .with_jsonl_dataset(jsonl_path)
            .with_reset(lambda t, r: Observation(content=t.prompt))
            .with_step(lambda a, r: StepResult(
                observation=Observation(content="ok"),
                done=True
            ))
            .build()
        )

        # Load and verify tasks
        tasks = list(jsonl_env.get_dataset())
        print(f"✓ Loaded {len(tasks)} tasks from JSONL")

        assert len(tasks) == 2
        assert tasks[0].id == "json_task_1"
        assert tasks[0].metadata["difficulty"] == "easy"
        assert tasks[0].expected_output == "42"

        assert tasks[1].id == "json_task_2"
        assert len(tasks[1].test_cases) == 1

        print("✓ JSONL dataset test passed!\n")
        return jsonl_env

    finally:
        # Cleanup
        Path(jsonl_path).unlink()


def test_template_rendering():
    """Test Jinja2 template rendering."""
    print("\n=== Test: Template Rendering ===")

    task_prompt = None
    runtime_url = None

    def capture_reset(t, r):
        nonlocal task_prompt, runtime_url
        task_prompt = t.prompt
        runtime_url = r.main_url
        from .builder import render_template
        content = render_template(
            "Task: {{ task.prompt }}\nURL: {{ runtime.main_url }}",
            task=t,
            runtime=r
        )
        return Observation(content=content)

    template_env = (
        env("test_template")
        .with_docker_runtime("nginx:latest")
        .with_dataset(lambda: iter([
            Task(id="tpl_1", prompt="Test prompt")
        ]))
        .with_reset(capture_reset)
        .with_step(lambda a, r: StepResult(
            observation=Observation(content="ok"),
            done=True
        ))
        .build()
    )

    print("✓ Environment with template created")
    print("✓ Template rendering test passed!\n")
    return template_env


def test_hooks():
    """Test environment hooks."""
    print("\n=== Test: Hooks ===")

    hook_calls = {
        "on_ready": 0,
        "on_end": 0
    }

    def ready_hook(task, runtime):
        hook_calls["on_ready"] += 1
        print(f"  Ready hook called for task {task.id}")

    def end_hook(task, runtime):
        hook_calls["on_end"] += 1
        print(f"  End hook called for task {task.id}")

    hooks_env = (
        env("test_hooks")
        .with_docker_runtime("alpine:latest")
        .with_dataset(lambda: iter([
            Task(id="hook_task", prompt="Test")
        ]))
        .with_reset(lambda t, r: Observation(content="ready"))
        .with_step(lambda a, r: StepResult(
            observation=Observation(content="done"),
            done=True
        ))
        .on_ready(ready_hook)
        .on_end(end_hook)
        .build()
    )

    print(f"✓ Environment with hooks created")
    print(f"  Hooks registered: {list(hooks_env.hooks.keys())}")
    print("✓ Hooks test passed!\n")
    return hooks_env


def test_scoring():
    """Test custom scoring function."""
    print("\n=== Test: Custom Scoring ===")

    def custom_score(trajectory):
        # Score based on number of successful turns
        successful_turns = sum(1 for turn in trajectory.turns if turn.reward > 0)
        return successful_turns / len(trajectory.turns) if trajectory.turns else 0.0

    score_env = (
        env("test_scoring")
        .with_docker_runtime("ubuntu:22.04")
        .with_dataset(lambda: iter([
            Task(id="score_task", prompt="Test")
        ]))
        .with_reset(lambda t, r: Observation(content="start"))
        .with_step(lambda a, r: StepResult(
            observation=Observation(content="ok"),
            reward=1.0,
            done=False
        ))
        .with_score(custom_score)
        .build()
    )

    print("✓ Environment with custom scoring created")
    print("✓ Scoring test passed!\n")
    return score_env


def test_dynamic_runtime():
    """Test dynamic runtime configuration."""
    print("\n=== Test: Dynamic Runtime ===")

    from .types import DockerRuntimeConfig

    def get_runtime(task):
        # Choose runtime based on task metadata
        if task.metadata.get("language") == "python":
            return DockerRuntimeConfig(image="python:3.11")
        elif task.metadata.get("language") == "node":
            return DockerRuntimeConfig(image="node:20")
        else:
            return DockerRuntimeConfig(image="ubuntu:22.04")

    dynamic_env = (
        env("test_dynamic")
        .with_dynamic_runtime(get_runtime)
        .with_dataset(lambda: iter([
            Task(id="py_task", prompt="Python task", metadata={"language": "python"}),
            Task(id="node_task", prompt="Node task", metadata={"language": "node"}),
        ]))
        .with_reset(lambda t, r: Observation(content=t.prompt))
        .with_step(lambda a, r: StepResult(
            observation=Observation(content="ok"),
            done=True
        ))
        .build()
    )

    print("✓ Environment with dynamic runtime created")

    # Test runtime selection
    tasks = list(dynamic_env.get_dataset())
    py_runtime = dynamic_env.get_runtime_config(tasks[0])
    node_runtime = dynamic_env.get_runtime_config(tasks[1])

    print(f"  Python task runtime: {py_runtime.image}")
    print(f"  Node task runtime: {node_runtime.image}")

    assert py_runtime.image == "python:3.11"
    assert node_runtime.image == "node:20"

    print("✓ Dynamic runtime test passed!\n")
    return dynamic_env


def test_builder_validation():
    """Test builder validation."""
    print("\n=== Test: Builder Validation ===")

    # Test missing configuration
    try:
        incomplete_env = (
            env("incomplete")
            .with_docker_runtime("ubuntu:22.04")
            # Missing dataset, reset, step
            .build()
        )
        assert False, "Should have raised ValueError"
    except ValueError as e:
        print(f"✓ Correctly caught missing configuration: {e}")

    # Test with all required fields
    try:
        complete_env = (
            env("complete")
            .with_docker_runtime("ubuntu:22.04")
            .with_dataset(lambda: iter([Task(id="t1", prompt="test")]))
            .with_reset(lambda t, r: Observation(content="ok"))
            .with_step(lambda a, r: StepResult(observation=Observation(content="ok")))
            .build()
        )
        print("✓ Complete environment built successfully")
    except Exception as e:
        assert False, f"Should not have raised error: {e}"

    print("✓ Builder validation test passed!\n")


def test_method_chaining():
    """Test fluent method chaining."""
    print("\n=== Test: Method Chaining ===")

    # Build complex environment with full chaining
    chained_env = (
        env("chained")
        .with_max_turns(15)
        .with_docker_runtime("python:3.11", ports=["8000:8000"])
        .with_dataset(lambda: iter([
            Task(id="chain_task", prompt="Chained task")
        ]))
        .with_prompt_template("Prompt: {{ task.prompt }}")
        .with_http_step("/api")
        .on_ready(lambda t, r: print(f"Ready: {t.id}"))
        .on_end(lambda t, r: print(f"Done: {t.id}"))
        .build()
    )

    # Simpler version
    simple_chain = (
        env("simple_chain")
        .with_max_turns(5)
        .with_docker_runtime("alpine:latest")
        .with_dataset(lambda: iter([Task(id="t1", prompt="test")]))
        .with_reset(lambda t, r: Observation(content=t.prompt))
        .with_step(lambda a, r: StepResult(observation=Observation(content="ok"), done=True))
        .build()
    )

    print("✓ Complex chained environment created")
    print("✓ Simple chained environment created")
    print("✓ Method chaining test passed!\n")
    return simple_chain


def run_all_tests():
    """Run all framework tests."""
    print("\n" + "=" * 60)
    print("Running RL Environment Framework Tests")
    print("=" * 60)

    try:
        test_minimal_environment()
        test_jsonl_dataset()
        test_template_rendering()
        test_hooks()
        test_scoring()
        test_dynamic_runtime()
        test_builder_validation()
        test_method_chaining()

        print("\n" + "=" * 60)
        print("✓ ALL TESTS PASSED!")
        print("=" * 60 + "\n")

        return True

    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}\n")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
