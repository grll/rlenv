"""Example usage of the config-driven RL environment framework."""

from pathlib import Path
from rlenv_config_driven import (
    load_env_config,
    create_env_from_config,
    run_episode,
)


def example_basic_usage():
    """Basic usage example."""
    print("=" * 80)
    print("Example 1: Basic Usage")
    print("=" * 80)

    # Load configuration from YAML
    config = load_env_config("example_config.yaml")

    # Create environment
    env = create_env_from_config(config)

    print(f"Environment: {config.name}")
    print(f"Max turns: {config.max_turns}")
    print(f"Loaded {len(env.tasks)} tasks")

    # Get first task
    if env.tasks:
        task = env.tasks[0]
        print(f"\nTask ID: {task.get('id')}")
        print(f"Prompt: {task.get('prompt', 'N/A')[:100]}...")

    # Clean up
    env.close()


def example_manual_episode():
    """Manual episode execution example."""
    print("\n" + "=" * 80)
    print("Example 2: Manual Episode Execution")
    print("=" * 80)

    # Load and create environment
    config = load_env_config("example_config.yaml")
    env = create_env_from_config(config)

    # Create a sample task (since we may not have a real dataset)
    sample_task = {
        'id': 'task_001',
        'prompt': 'Write a Python function that calculates the factorial of a number.',
        'metadata': {
            'language': 'python',
            'version': '3.11',
            'difficulty': 'easy'
        }
    }

    print(f"Task: {sample_task['prompt']}")

    # Reset environment (in real usage, runtime would start)
    # Note: This will try to start Docker, which may fail in this demo
    try:
        reset_result = env.reset(sample_task)
        print(f"\nInitial observation:")
        print(reset_result['observation'][:200] + "...")

        # Simulate agent actions
        actions = [
            "def factorial(n):\n    return 1 if n <= 1 else n * factorial(n-1)",
            "# Testing the function\nprint(factorial(5))",
        ]

        for i, action in enumerate(actions):
            print(f"\n--- Turn {i + 1} ---")
            print(f"Action: {action[:100]}...")

            # Execute step
            step_result = env.step(action)

            print(f"Reward: {step_result['reward']}")
            print(f"Done: {step_result['done']}")
            print(f"Observation: {step_result['observation'][:150]}...")

            if step_result['done'] or step_result['truncated']:
                break

        # Get final trajectory
        trajectory = env.get_trajectory()
        score = env.score(trajectory)

        print(f"\n--- Episode Complete ---")
        print(f"Total steps: {len(trajectory['steps'])}")
        print(f"Total reward: {trajectory['total_reward']}")
        print(f"Score: {score}")
        print(f"Success: {trajectory['success']}")

    except Exception as e:
        print(f"Note: Episode execution skipped (runtime not available): {e}")

    finally:
        env.close()


def example_batch_processing():
    """Batch processing example."""
    print("\n" + "=" * 80)
    print("Example 3: Batch Processing")
    print("=" * 80)

    config = load_env_config("example_config.yaml")
    env = create_env_from_config(config)

    # Create sample tasks
    sample_tasks = [
        {
            'id': f'task_{i:03d}',
            'prompt': f'Sample coding task {i}',
            'metadata': {'language': 'python', 'version': '3.11'}
        }
        for i in range(3)
    ]

    results = []

    for task in sample_tasks:
        print(f"\nProcessing task: {task['id']}")

        try:
            # In real usage, you'd run the full episode
            # For demo, just show the structure
            trajectory = {
                'task_id': task['id'],
                'task': task,
                'steps': [],
                'total_reward': 0.0,
                'success': False,
                'metadata': {}
            }

            results.append({
                'task_id': task['id'],
                'score': 0.0,
                'success': False
            })

        except Exception as e:
            print(f"Error processing task {task['id']}: {e}")

    print(f"\n--- Batch Results ---")
    print(f"Total tasks: {len(results)}")
    success_rate = sum(1 for r in results if r['success']) / len(results) if results else 0
    print(f"Success rate: {success_rate:.2%}")
    avg_score = sum(r['score'] for r in results) / len(results) if results else 0
    print(f"Average score: {avg_score:.3f}")

    env.close()


def example_context_manager():
    """Using environment as context manager."""
    print("\n" + "=" * 80)
    print("Example 4: Context Manager Usage")
    print("=" * 80)

    config = load_env_config("example_config.yaml")

    # Use environment as context manager (auto cleanup)
    with create_env_from_config(config) as env:
        print(f"Environment: {config.name}")
        print(f"Tasks loaded: {len(env.tasks)}")

        # Environment will be automatically closed on exit

    print("Environment cleaned up automatically")


def example_custom_dataset():
    """Example with custom dataset loading."""
    print("\n" + "=" * 80)
    print("Example 5: Custom Dataset")
    print("=" * 80)

    # This shows how you'd create a config programmatically
    from rlenv_config_driven.schema import (
        EnvConfigSchema,
        RuntimeConfigSchema,
        DatasetConfigSchema,
        ResetConfigSchema,
        StepConfigSchema,
        ScoringConfigSchema,
    )

    config = EnvConfigSchema(
        name="custom_env",
        max_turns=5,
        runtime=RuntimeConfigSchema(
            type="local",
        ),
        dataset=DatasetConfigSchema(
            type="json",
            path="data/custom_tasks.json"
        ),
        reset=ResetConfigSchema(
            prompt_template="Task: {{ task.prompt }}"
        ),
        step=StepConfigSchema(
            type="http",
            endpoint="/execute",
            observation_template="{{ response.output }}"
        ),
        scoring=ScoringConfigSchema(
            type="final_reward"
        )
    )

    print(f"Created config: {config.name}")
    print(f"Runtime: {config.runtime.type}")
    print(f"Dataset: {config.dataset.type}")

    # Could save this config
    from rlenv_config_driven import save_config
    # save_config(config, "custom_config.yaml")


def main():
    """Run all examples."""
    print("Config-Driven RL Environment Framework Examples")
    print("=" * 80)

    try:
        example_basic_usage()
        example_manual_episode()
        example_batch_processing()
        example_context_manager()
        example_custom_dataset()

    except Exception as e:
        print(f"\nError running examples: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 80)
    print("Examples complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
