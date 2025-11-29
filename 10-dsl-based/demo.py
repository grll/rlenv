#!/usr/bin/env python3
"""
Demo script showcasing the Functional RL Environment Framework.

This demonstrates how to use the framework without requiring Docker.
"""

from src.rlenv_functional import (
    create_env,
    run_episode,
    create_scripted_policy,
    create_static_dataset,
    evaluate_policy,
    Task,
    Observation,
    StepResult,
    EnvState,
    LocalRuntimeConfig,
    Trajectory,
)
from src.rlenv_functional.combinators import pipe, compose


def main():
    """Run demos of the functional RL framework."""

    print("=" * 70)
    print("Functional RL Environment Framework - Demo")
    print("=" * 70)
    print()

    # Demo 1: Simple Math Environment
    print("Demo 1: Simple Math QA Environment")
    print("-" * 70)

    # Define environment functions
    def math_runtime(task):
        import tempfile
        return LocalRuntimeConfig(working_dir=tempfile.mkdtemp())

    tasks = [
        Task(id="1", prompt="What is 5 + 3?", expected_output="8"),
        Task(id="2", prompt="What is 10 - 4?", expected_output="6"),
        Task(id="3", prompt="What is 3 * 4?", expected_output="12"),
    ]

    def math_dataset():
        yield from tasks

    def math_reset(task, runtime):
        return Observation(content=f"Question: {task.prompt}\nYour answer:")

    def math_step(action, runtime, state):
        expected = state.data.get("expected", "")
        correct = action.strip() == expected
        new_state = state.next_turn(action)
        reward = 1.0 if correct else -0.1
        done = correct or state.turn >= 2  # Max 3 attempts

        if correct:
            obs = Observation(content="Correct! ✓")
        else:
            obs = Observation(content=f"Incorrect. Try again. (Attempt {state.turn + 1})")

        return StepResult(obs, reward=reward, done=done), new_state

    # Create environment
    math_env = create_env(
        name="math_qa",
        runtime_fn=math_runtime,
        dataset_fn=math_dataset,
        reset_fn=math_reset,
        step_fn=math_step,
        max_turns=3
    )

    # Create a perfect policy
    def perfect_policy(obs, state):
        # Map question to answer
        answers = {"5 + 3": "8", "10 - 4": "6", "3 * 4": "12"}
        for question, answer in answers.items():
            if question in obs.content:
                return answer
        return "0"

    # Run episodes
    print("\nRunning episodes with perfect policy:\n")

    for i, task in enumerate(math_env.dataset_fn(), 1):
        # Inject expected answer into initial state
        from src.rlenv_functional.runtime import create_runtime

        runtime_config = math_env.runtime_fn(task)
        runtime_ctx, cleanup = create_runtime(runtime_config)

        try:
            # Create initial state with expected answer
            initial_state = EnvState().with_data(expected=task.expected_output)

            # Reset
            obs = math_env.reset_fn(task, runtime_ctx)
            print(f"Episode {i}: {task.prompt}")

            # Get action
            action = perfect_policy(obs, initial_state)
            print(f"  Answer: {action}")

            # Take step
            result, new_state = math_env.step_fn(action, runtime_ctx, initial_state)
            print(f"  Result: {result.observation.content}")
            print(f"  Reward: {result.reward}")
            print()
        finally:
            cleanup()

    # Demo 2: Function Composition
    print("\nDemo 2: Function Composition")
    print("-" * 70)

    # Demonstrate combinators
    add_one = lambda x: x + 1
    double = lambda x: x * 2
    square = lambda x: x ** 2

    # Compose functions
    f = compose(add_one, double)  # add_one(double(x))
    result = f(5)
    print(f"compose(add_one, double)(5) = add_one(double(5)) = {result}")

    # Pipe values
    result = pipe(5, double, add_one, square)  # ((5*2)+1)^2
    print(f"pipe(5, double, add_one, square) = {result}")

    # Demo 3: Trajectory Collection
    print("\n\nDemo 3: Trajectory Collection")
    print("-" * 70)

    # Create a simple counting environment
    def counter_runtime(task):
        import tempfile
        return LocalRuntimeConfig(working_dir=tempfile.mkdtemp())

    def counter_dataset():
        for i in range(1, 4):
            yield Task(id=f"count_{i}", prompt=f"Count to {i}", expected_output=str(i))

    def counter_reset(task, runtime):
        return Observation(content=f"Task: {task.prompt}")

    def counter_step(action, runtime, state):
        expected = state.data.get("expected", "0")
        correct = action.strip() == expected
        new_state = state.next_turn(action)
        return StepResult(
            Observation("Success!" if correct else "Try again"),
            reward=1.0 if correct else 0.0,
            done=correct
        ), new_state

    counter_env = create_env(
        name="counter",
        runtime_fn=counter_runtime,
        dataset_fn=counter_dataset,
        reset_fn=counter_reset,
        step_fn=counter_step,
        max_turns=3
    )

    # Simple policy
    def simple_counter_policy(obs, state):
        # Extract number from prompt
        import re
        match = re.search(r'Count to (\d+)', obs.content)
        if match:
            return match.group(1)
        return "1"

    print("\nRunning episodes and collecting trajectories:\n")

    # Manually run episodes to demonstrate trajectory collection
    trajectories = []
    for task in counter_env.dataset_fn():
        runtime_config = counter_env.runtime_fn(task)
        runtime_ctx, cleanup = create_runtime(runtime_config)

        try:
            # Initialize with expected output
            initial_state = EnvState().with_data(expected=task.expected_output)

            # Reset
            obs = counter_env.reset_fn(task, runtime_ctx)

            # Get action
            action = simple_counter_policy(obs, initial_state)

            # Take step
            result, new_state = counter_env.step_fn(action, runtime_ctx, initial_state)

            # Create trajectory
            from src.rlenv_functional.types import Step
            steps = [Step(action=action, observation=result.observation.content, reward=result.reward)]
            traj = Trajectory(task=task, steps=tuple(steps), final_score=result.reward)
            trajectories.append(traj)

            print(f"Task: {task.prompt}")
            print(f"  Action: {action}")
            print(f"  Reward: {result.reward}")
            print(f"  Success: {result.done}")
            print()
        finally:
            cleanup()

    print(f"Collected {len(trajectories)} trajectories")
    avg_reward = sum(t.total_reward for t in trajectories) / len(trajectories)
    print(f"Average reward: {avg_reward:.2f}")

    # Demo 4: Immutability
    print("\n\nDemo 4: Immutability Demonstration")
    print("-" * 70)

    state1 = EnvState()
    state2 = state1.next_turn("action1")
    state3 = state2.next_turn("action2").with_data(score=100)

    print(f"state1: turn={state1.turn}, history={state1.history}, data={state1.data}")
    print(f"state2: turn={state2.turn}, history={state2.history}, data={state2.data}")
    print(f"state3: turn={state3.turn}, history={state3.history}, data={state3.data}")
    print("\nNotice: Each state is independent and immutable!")

    print("\n" + "=" * 70)
    print("Demo Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
