#!/usr/bin/env python3
"""
Demo script showing how to use the mixin composition framework.

This demonstrates:
1. Creating environments by composing mixins
2. Loading tasks from different sources
3. Basic environment usage patterns
"""

import sys
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rlenv_mixin_composition import (
    BaseEnv,
    Task,
    Observation,
    DockerRuntimeMixin,
    DynamicDockerRuntimeMixin,
    JSONLDatasetMixin,
    GeneratedDatasetMixin,
    CSVDatasetMixin,
    BinaryRewardMixin,
    TestBasedRewardMixin,
)


# Example 1: Simple Environment
class SimpleEnv(DockerRuntimeMixin, GeneratedDatasetMixin, BinaryRewardMixin, BaseEnv):
    """Simplest possible environment."""

    name = "simple"
    docker_image = "python:3.11"
    num_tasks = 3

    def generate_task(self, index):
        return Task(
            id=f"simple_{index}",
            prompt=f"Solve problem {index}",
        )


# Example 2: JSONL-based Environment
class JSONLEnv(DockerRuntimeMixin, JSONLDatasetMixin, TestBasedRewardMixin, BaseEnv):
    """Environment loading tasks from JSONL file."""

    name = "jsonl"
    docker_image = "python:3.11"
    dataset_path = str(Path(__file__).parent / "python_tasks.jsonl")


# Example 3: CSV-based Environment
class CSVEnv(DockerRuntimeMixin, CSVDatasetMixin, BinaryRewardMixin, BaseEnv):
    """Environment loading tasks from CSV file."""

    name = "csv"
    docker_image = "python:3.11"
    csv_path = str(Path(__file__).parent / "tasks.csv")


# Example 4: Multi-Language Environment
class MultiLangEnv(
    DynamicDockerRuntimeMixin,
    JSONLDatasetMixin,
    TestBasedRewardMixin,
    BaseEnv,
):
    """Environment with dynamic runtime selection."""

    name = "multilang"

    # Runtime selection based on task metadata
    image_mapping = {
        "python": "python:3.11-slim",
        "javascript": "node:20-alpine",
        "rust": "rust:1.75-slim",
        "go": "golang:1.21-alpine",
    }
    runtime_key_field = "language"

    dataset_path = str(Path(__file__).parent / "multilang_tasks.jsonl")


def demo_simple():
    """Demo SimpleEnv."""
    print("\n" + "=" * 60)
    print("Demo 1: Simple Generated Environment")
    print("=" * 60)

    env = SimpleEnv()
    print(f"Environment: {env.name}")
    print(f"Max turns: {env.max_turns}")

    # Show tasks
    print("\nTasks:")
    for i, task in enumerate(env.get_dataset(), 1):
        print(f"  {i}. {task.id}: {task.prompt}")

        # Show runtime config
        config = env.get_runtime(task)
        print(f"     Runtime: {config.to_dict()['image']}")

        # Demo reward computation
        reward_success = env.compute_reward(task, "action", {"success": True})
        reward_fail = env.compute_reward(task, "action", {"success": False})
        print(f"     Rewards: success={reward_success}, fail={reward_fail}")


def demo_jsonl():
    """Demo JSONLEnv."""
    print("\n" + "=" * 60)
    print("Demo 2: JSONL Dataset Environment")
    print("=" * 60)

    env = JSONLEnv()
    print(f"Environment: {env.name}")
    print(f"Dataset: {env.dataset_path}")

    # Check if file exists
    if not Path(env.dataset_path).exists():
        print(f"\nWarning: Dataset file not found: {env.dataset_path}")
        print("Run this script from the examples/ directory")
        return

    print("\nTasks:")
    for i, task in enumerate(env.get_dataset(), 1):
        print(f"  {i}. {task.id}: {task.prompt[:60]}...")
        print(f"     Metadata: {task.metadata}")

        if task.test_cases:
            print(f"     Test cases: {len(task.test_cases)}")


def demo_csv():
    """Demo CSVEnv."""
    print("\n" + "=" * 60)
    print("Demo 3: CSV Dataset Environment")
    print("=" * 60)

    env = CSVEnv()
    print(f"Environment: {env.name}")
    print(f"Dataset: {env.csv_path}")

    # Check if file exists
    if not Path(env.csv_path).exists():
        print(f"\nWarning: Dataset file not found: {env.csv_path}")
        return

    print("\nTasks:")
    for i, task in enumerate(env.get_dataset(), 1):
        print(f"  {i}. {task.id}: {task.prompt}")
        print(f"     Metadata: {task.metadata}")


def demo_multilang():
    """Demo MultiLangEnv."""
    print("\n" + "=" * 60)
    print("Demo 4: Multi-Language Environment (Dynamic Runtime)")
    print("=" * 60)

    env = MultiLangEnv()
    print(f"Environment: {env.name}")

    # Check if file exists
    if not Path(env.dataset_path).exists():
        print(f"\nWarning: Dataset file not found: {env.dataset_path}")
        return

    print("\nLanguage -> Docker Image Mapping:")
    for lang, image in env.image_mapping.items():
        print(f"  {lang}: {image}")

    print("\nTasks with Dynamic Runtime Selection:")
    for i, task in enumerate(env.get_dataset(), 1):
        print(f"\n  {i}. {task.id}: {task.prompt[:50]}...")

        language = task.metadata.get("language", "unknown")
        print(f"     Language: {language}")

        # Get runtime config (dynamically selected)
        config = env.get_runtime(task)
        print(f"     Selected image: {config.to_dict()['image']}")


def demo_mixin_inspection():
    """Show mixin composition details."""
    print("\n" + "=" * 60)
    print("Demo 5: Mixin Inspection")
    print("=" * 60)

    environments = [
        ("SimpleEnv", SimpleEnv),
        ("JSONLEnv", JSONLEnv),
        ("CSVEnv", CSVEnv),
        ("MultiLangEnv", MultiLangEnv),
    ]

    for name, env_class in environments:
        print(f"\n{name}:")
        print(f"  Base classes: {[c.__name__ for c in env_class.__bases__]}")

        # Get all mixins in MRO
        mixins = [cls.__name__ for cls in env_class.__mro__ if cls.__name__.endswith("Mixin")]
        print(f"  Mixins in MRO: {mixins}")

        # Show key attributes
        env = env_class()
        print(f"  Key attributes:")
        print(f"    - name: {env.name}")
        print(f"    - max_turns: {env.max_turns}")

        if hasattr(env, 'docker_image'):
            print(f"    - docker_image: {env.docker_image}")
        if hasattr(env, 'dataset_path'):
            print(f"    - dataset_path: {env.dataset_path}")


def main():
    """Run all demos."""
    print("\n")
    print("=" * 60)
    print("RL Environment Framework - Mixin Composition Demo")
    print("=" * 60)

    demos = [
        demo_simple,
        demo_jsonl,
        demo_csv,
        demo_multilang,
        demo_mixin_inspection,
    ]

    for demo in demos:
        try:
            demo()
        except Exception as e:
            print(f"\nError in {demo.__name__}: {e}")

    print("\n" + "=" * 60)
    print("Demo Complete!")
    print("=" * 60 + "\n")

    print("\nKey Takeaways:")
    print("  1. Environments are composed by mixing together behavior modules")
    print("  2. Each mixin provides specific functionality (runtime, dataset, scoring)")
    print("  3. Configuration is done via class attributes")
    print("  4. Dynamic behavior is achieved through metadata-driven selection")
    print("  5. The same mixins can be reused across different environments")


if __name__ == "__main__":
    main()
