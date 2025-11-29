"""
RL Environment Framework - Builder Pattern Demo

This demonstrates the fluent builder API for creating RL environments.
"""

from src.rlenv_builder_pattern import env, EpisodeRunner, DummyAgent
from src.rlenv_builder_pattern.types import Task, Observation, StepResult


def demo_basic_usage():
    """Demonstrate basic usage of the builder pattern."""
    print("\n" + "=" * 70)
    print("RL Environment Framework - Builder Pattern Demo")
    print("=" * 70)

    # Example 1: Simple environment with fluent API
    print("\n1. Creating a simple code execution environment...")

    code_env = (
        env("demo_code_execution")
        .with_max_turns(5)
        .with_docker_runtime("python:3.11-slim")
        .with_dataset(lambda: iter([
            Task(
                id="demo_task_1",
                prompt="Write a function to calculate fibonacci numbers",
                expected_output="0, 1, 1, 2, 3, 5, 8"
            )
        ]))
        .with_prompt_template(
            "Task: {{ task.prompt }}\n"
            "Expected: {{ task.expected_output }}"
        )
        .with_step(lambda action, runtime: StepResult(
            observation=Observation(
                content=f"Executed: {action[:50]}...",
                metadata={"turn": 1}
            ),
            reward=1.0,
            done=True
        ))
        .build()
    )

    print(f"   ✓ Environment created: {code_env.name}")
    print(f"   ✓ Max turns: {code_env.max_turns}")
    print(f"   ✓ Dataset: {len(list(code_env.get_dataset()))} tasks")

    # Example 2: Environment with hooks
    print("\n2. Creating environment with lifecycle hooks...")

    hook_env = (
        env("demo_with_hooks")
        .with_max_turns(3)
        .with_docker_runtime("alpine:latest")
        .with_dataset(lambda: iter([
            Task(id="hook_demo", prompt="Test hooks")
        ]))
        .with_reset(lambda t, r: Observation(
            content=f"Starting task: {t.id}"
        ))
        .with_step(lambda a, r: StepResult(
            observation=Observation(content=f"Action: {a}"),
            reward=0.5,
            done=False
        ))
        .on_ready(lambda task, runtime: print(
            f"   → on_ready called for task {task.id}"
        ))
        .on_end(lambda task, runtime: print(
            f"   → on_end called for task {task.id}"
        ))
        .build()
    )

    print(f"   ✓ Environment created: {hook_env.name}")
    print(f"   ✓ Hooks registered: {list(hook_env.hooks.keys())}")

    # Example 3: Dynamic runtime based on task
    print("\n3. Creating environment with dynamic runtime selection...")

    from src.rlenv_builder_pattern.types import DockerRuntimeConfig

    def select_runtime(task):
        language = task.metadata.get("language", "python")
        runtime_map = {
            "python": "python:3.11",
            "node": "node:20-slim",
            "ruby": "ruby:3.2-slim"
        }
        image = runtime_map.get(language, "ubuntu:22.04")
        print(f"   → Selected runtime for {language}: {image}")
        return DockerRuntimeConfig(image=image)

    dynamic_env = (
        env("demo_dynamic")
        .with_dynamic_runtime(select_runtime)
        .with_dataset(lambda: iter([
            Task(id="py", prompt="Python task", metadata={"language": "python"}),
            Task(id="js", prompt="Node task", metadata={"language": "node"}),
            Task(id="rb", prompt="Ruby task", metadata={"language": "ruby"}),
        ]))
        .with_reset(lambda t, r: Observation(content=t.prompt))
        .with_step(lambda a, r: StepResult(
            observation=Observation(content="executed"),
            done=True
        ))
        .build()
    )

    print(f"   ✓ Environment created: {dynamic_env.name}")

    # Test runtime selection
    for task in dynamic_env.get_dataset():
        runtime_config = dynamic_env.get_runtime_config(task)

    # Example 4: Custom scoring
    print("\n4. Creating environment with custom scoring...")

    def calculate_score(trajectory):
        if not trajectory.turns:
            return 0.0
        avg_reward = sum(t.reward for t in trajectory.turns) / len(trajectory.turns)
        turn_penalty = len(trajectory.turns) * 0.1
        return max(0.0, avg_reward - turn_penalty)

    scored_env = (
        env("demo_scored")
        .with_docker_runtime("ubuntu:22.04")
        .with_dataset(lambda: iter([
            Task(id="score_test", prompt="Test scoring")
        ]))
        .with_reset(lambda t, r: Observation(content="start"))
        .with_step(lambda a, r: StepResult(
            observation=Observation(content="ok"),
            reward=1.0,
            done=False
        ))
        .with_score(calculate_score)
        .build()
    )

    print(f"   ✓ Environment created: {scored_env.name}")
    print(f"   ✓ Custom scoring function: {scored_env.score_fn.__name__}")

    print("\n" + "=" * 70)
    print("✓ Demo completed successfully!")
    print("=" * 70 + "\n")


def demo_testing():
    """Run framework tests."""
    print("\n" + "=" * 70)
    print("Running Framework Tests")
    print("=" * 70)

    from src.rlenv_builder_pattern.test_framework import run_all_tests
    run_all_tests()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "test":
        demo_testing()
    else:
        demo_basic_usage()
        print("\nRun 'python main.py test' to run framework tests\n")
