#!/usr/bin/env python3
"""Demo script for protocol-based RL environment framework.

This script demonstrates the key features of the protocol-based approach.
"""

import sys
import logging
from pathlib import Path

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent / "src"))

from rlenv_protocol_based import (
    Environment,
    Task,
    Observation,
    StepResult,
    LocalRuntimeConfig,
    RuntimeContext,
    EpisodeRunner,
    validate_environment,
    get_protocol_info,
)
from rlenv_protocol_based.example import BashEnv, WebTestEnv, SimpleDockerEnv


def demo_1_protocol_checking():
    """Demo 1: Protocol checking with isinstance."""
    print("\n" + "=" * 70)
    print("DEMO 1: Protocol Checking")
    print("=" * 70)

    print("\nCreating environment instances...")

    # Create different environment implementations
    bash_env = BashEnv()
    web_env = WebTestEnv()
    docker_env = SimpleDockerEnv()

    envs = [
        ("BashEnv", bash_env),
        ("WebTestEnv", web_env),
        ("SimpleDockerEnv", docker_env),
    ]

    print("\nChecking protocol compliance using isinstance():\n")

    for name, env in envs:
        print(f"{name}:")
        print(f"  isinstance(env, Environment): {isinstance(env, Environment)}")
        print(f"  env.name: {env.name}")
        print(f"  env.max_turns: {env.max_turns}")

        # Validate
        try:
            validate_environment(env)
            print(f"  ✓ Validation passed!")
        except Exception as e:
            print(f"  ✗ Validation failed: {e}")

        print()

    print("Key Point: No inheritance required - just implement the methods!")


def demo_2_custom_environment():
    """Demo 2: Create a custom environment from scratch."""
    print("\n" + "=" * 70)
    print("DEMO 2: Custom Environment (No Inheritance)")
    print("=" * 70)

    print("\nCreating a custom environment without inheritance...\n")

    # Define environment inline - no inheritance!
    class CalculatorEnv:
        """Simple calculator environment."""

        name = "calculator"
        max_turns = 3

        def __init__(self):
            self.result = 0

        def get_runtime(self, task: Task):
            return LocalRuntimeConfig(working_dir="/tmp")

        def get_dataset(self):
            return iter([
                Task(id="add", description="Calculate 2 + 2"),
                Task(id="multiply", description="Calculate 5 * 6"),
            ])

        def reset(self, task: Task, runtime: RuntimeContext) -> Observation:
            self.result = 0
            return Observation(
                output=f"Calculator ready. {task.description}",
                metadata={"result": self.result},
                done=False,
            )

        def step(self, action: str, runtime: RuntimeContext) -> StepResult:
            # Parse simple math expressions
            try:
                self.result = eval(action)  # Note: eval is dangerous in production!
                obs = Observation(
                    output=f"Result: {self.result}",
                    metadata={"result": self.result},
                    done=True,
                )
                return StepResult(observation=obs, reward=1.0, done=True)
            except Exception as e:
                obs = Observation(
                    output=f"Error: {e}",
                    metadata={"error": str(e)},
                    done=False,
                )
                return StepResult(observation=obs, reward=0.0, done=False)

        def score(self, trajectory):
            if not trajectory.steps:
                return 0.0
            _, final_obs = trajectory.steps[-1]
            return 1.0 if final_obs.done else 0.0

    # Create instance
    calc_env = CalculatorEnv()

    print(f"Environment: {calc_env.name}")
    print(f"Max turns: {calc_env.max_turns}")

    # Check protocol
    print(f"\nisinstance(calc_env, Environment): {isinstance(calc_env, Environment)}")

    # Validate
    try:
        validate_environment(calc_env)
        print("✓ Validation passed!")
    except Exception as e:
        print(f"✗ Validation failed: {e}")

    # Show protocol info
    print("\nProtocol info:")
    info = get_protocol_info(calc_env)
    for protocol_name, implemented in info["implements"].items():
        status = "✓" if implemented else "✗"
        print(f"  {status} {protocol_name}")

    print("\nKey Point: Just implement the methods - it works!")


def demo_3_protocol_info():
    """Demo 3: Inspect protocol implementation details."""
    print("\n" + "=" * 70)
    print("DEMO 3: Protocol Inspection")
    print("=" * 70)

    env = BashEnv()

    print(f"\nInspecting {env.name} environment...\n")

    info = get_protocol_info(env)

    print("Protocols implemented:")
    for protocol, status in info["implements"].items():
        symbol = "✓" if status else "✗"
        print(f"  {symbol} {protocol}")

    print("\nRequired attributes:")
    for attr, has_it in info["attributes"].items():
        symbol = "✓" if has_it else "✗"
        print(f"  {symbol} {attr}")

    print("\nRequired methods:")
    for method, has_it in info["methods"].items():
        symbol = "✓" if has_it else "✗"
        print(f"  {symbol} {method}()")


def demo_4_dataset_and_runtime():
    """Demo 4: Dataset and runtime configuration."""
    print("\n" + "=" * 70)
    print("DEMO 4: Dataset and Runtime Configuration")
    print("=" * 70)

    env = BashEnv()

    print(f"\nEnvironment: {env.name}\n")

    # Get dataset
    print("Dataset tasks:")
    dataset = list(env.get_dataset())
    for i, task in enumerate(dataset, 1):
        print(f"  {i}. {task.id}: {task.description}")

    # Get runtime for first task
    print("\nRuntime configuration for first task:")
    task = dataset[0]
    runtime_config = env.get_runtime(task)

    print(f"  Type: {runtime_config.runtime_type}")
    print(f"  Working dir: {runtime_config.working_dir}")
    print(f"  Environment vars: {runtime_config.environment}")


def demo_5_comparison():
    """Demo 5: Compare with traditional inheritance."""
    print("\n" + "=" * 70)
    print("DEMO 5: Protocol vs. Traditional Inheritance")
    print("=" * 70)

    print("\nTraditional Approach (inheritance):")
    print("""
    class MyEnv(BaseEnvironment):
        def step(self, action):
            ...

    # Must inherit from BaseEnvironment
    # Tightly coupled to base class
    # Hard to test individual methods
    """)

    print("Protocol Approach (structural typing):")
    print("""
    class MyEnv:
        name = "my_env"
        max_turns = 10

        def step(self, action):
            ...

    # No inheritance required!
    # Duck typing - just implement the methods
    # isinstance(env, Environment) still works!
    # Easy to test and mock
    """)

    print("\nBoth approaches work, but protocols are more flexible!\n")

    # Show it works
    env = BashEnv()
    print(f"isinstance(BashEnv(), Environment) = {isinstance(env, Environment)}")
    print("No inheritance needed!")


def main():
    """Run all demos."""
    logging.basicConfig(
        level=logging.WARNING,  # Reduce noise
        format="%(levelname)s: %(message)s",
    )

    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 68 + "║")
    print("║" + "  Protocol-Based RL Environment Framework".center(68) + "║")
    print("║" + "  Demonstration".center(68) + "║")
    print("║" + " " * 68 + "║")
    print("╚" + "═" * 68 + "╝")

    try:
        demo_1_protocol_checking()
        demo_2_custom_environment()
        demo_3_protocol_info()
        demo_4_dataset_and_runtime()
        demo_5_comparison()

        print("\n" + "=" * 70)
        print("All demos completed successfully!")
        print("=" * 70 + "\n")

        print("Next steps:")
        print("  - Run tests: pytest tests/")
        print("  - Try examples: python -m rlenv_protocol_based.example")
        print("  - Start server: uvicorn demo_server:app --reload")
        print()

    except Exception as e:
        print(f"\n✗ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
