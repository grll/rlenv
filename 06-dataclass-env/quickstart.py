#!/usr/bin/env python
"""
Quickstart script for the dataclass-based RL environment framework.

This script demonstrates the basic usage without requiring Docker.
"""

from rlenv_dataclass_env import (
    Env,
    Task,
    Observation,
    StepResult,
    EpisodeRunner,
)


def main():
    print("=" * 80)
    print("Dataclass-Based RL Environment Framework - Quickstart")
    print("=" * 80)

    # 1. Create a simple test environment (no Docker required)
    print("\n[1] Creating test environment...")

    def mock_runtime(task):
        from rlenv_dataclass_env import DockerRuntimeConfig
        return DockerRuntimeConfig(image="mock:latest")

    def mock_reset(task, runtime):
        return Observation(content=task.prompt)

    def mock_step(action, runtime):
        # Simple mock: longer actions get more reward
        reward = min(len(action) / 50.0, 1.0)
        done = len(action) > 30 or "done" in action.lower()

        return StepResult(
            observation=Observation(
                content=f"Executed: {action[:50]}...",
                metadata={"action_length": len(action)}
            ),
            reward=reward,
            done=done,
            info={"step_count": 1}
        )

    def mock_dataset():
        return [
            Task(
                id="task_1",
                prompt="Write a function to calculate factorial",
                metadata={"difficulty": "easy"}
            ),
            Task(
                id="task_2",
                prompt="Implement binary search",
                metadata={"difficulty": "medium"}
            ),
        ]

    env = Env(
        name="quickstart_env",
        max_turns=5,
        timeout=30,
        runtime_fn=mock_runtime,
        dataset_fn=mock_dataset,
        reset_fn=mock_reset,
        step_fn=mock_step
    )

    print(f"   Created environment: {env.name}")
    print(f"   Max turns: {env.max_turns}")
    print(f"   Timeout: {env.timeout}s")

    # 2. Define a simple agent
    print("\n[2] Defining agent...")

    turn_count = 0

    def simple_agent(observation: Observation) -> str:
        """A simple agent that generates actions based on observation."""
        nonlocal turn_count
        turn_count += 1

        if turn_count == 1:
            return f"Analyzing: {observation.content}"
        elif turn_count == 2:
            return "Implementing solution with proper error handling done"
        else:
            return "Finalizing and testing the solution done"

    print("   Agent defined")

    # 3. Run a single episode (mock - no actual Docker)
    print("\n[3] Running mock episode...")
    print("   NOTE: This uses mock functions, no Docker containers are started")

    # Create a manual mock trajectory since we can't start Docker
    from rlenv_dataclass_env.types import Trajectory, Step

    task = Task(
        id="demo_task",
        prompt="Write a function to reverse a string",
        metadata={"difficulty": "easy"}
    )

    trajectory = Trajectory(task=task)

    # Simulate episode
    obs = Observation(content=task.prompt)

    for i in range(3):
        action = simple_agent(obs)
        result = mock_step(action, None)

        step = Step(
            action=action,
            observation=result.observation,
            reward=result.reward,
            done=result.done,
            info=result.info
        )

        trajectory.add_step(step)
        print(f"   Turn {i+1}: action='{action[:40]}...', reward={result.reward:.2f}, done={result.done}")

        obs = result.observation

        if result.done:
            break

    print(f"\n   Episode complete!")
    print(f"   Total steps: {len(trajectory.steps)}")
    print(f"   Total reward: {trajectory.total_reward:.2f}")

    # 4. Display trajectory
    print("\n[4] Trajectory summary:")
    print(f"   Task ID: {trajectory.task.id}")
    print(f"   Task prompt: {trajectory.task.prompt}")
    print(f"   Steps taken: {len(trajectory.steps)}")
    print(f"   Total reward: {trajectory.total_reward:.2f}")

    # 5. Show serialization
    print("\n[5] Trajectory serialization:")
    traj_dict = trajectory.to_dict()
    print(f"   Serialized to dict with {len(traj_dict.keys())} keys")
    print(f"   Keys: {list(traj_dict.keys())}")

    print("\n" + "=" * 80)
    print("Quickstart complete!")
    print("\nNext steps:")
    print("  - See example.py for more complex examples")
    print("  - See README.md for full documentation")
    print("  - Run tests: pytest tests/")
    print("  - Create your own environment with real Docker containers")
    print("=" * 80)


if __name__ == "__main__":
    main()
