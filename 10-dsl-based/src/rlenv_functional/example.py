"""Complete functional example: Code execution environment.

This demonstrates how to build a full RL environment using the functional approach.
"""

from typing import Iterator
from .types import (
    Task,
    Observation,
    StepResult,
    EnvState,
    RuntimeConfig,
    RuntimeContext,
    DockerRuntimeConfig,
    Trajectory,
)
from .env import create_env, Env
from .runtime import execute_command, write_file, read_file
from .runner import (
    run_episode,
    run_episode_interactive,
    collect_trajectories,
    evaluate_policy,
    create_random_policy,
    create_scripted_policy,
)


# ==============================================================================
# Example 1: Simple Code Execution Environment
# ==============================================================================

def code_runtime(task: Task) -> RuntimeConfig:
    """Runtime function: Select Python version from task metadata."""
    version = task.metadata.get("python_version", "3.11")
    return DockerRuntimeConfig(
        image=f"python:{version}",
        timeout=60
    )


def code_dataset() -> Iterator[Task]:
    """Dataset function: Generate simple coding tasks."""
    problems = [
        {
            "id": "sum",
            "prompt": "Write a Python function that returns the sum of two numbers.",
            "test": "assert solution(2, 3) == 5",
            "expected": "def solution(a, b):\n    return a + b\n"
        },
        {
            "id": "factorial",
            "prompt": "Write a Python function that computes factorial of n.",
            "test": "assert solution(5) == 120",
            "expected": "def solution(n):\n    if n <= 1:\n        return 1\n    return n * solution(n-1)\n"
        },
        {
            "id": "fibonacci",
            "prompt": "Write a Python function that returns the nth Fibonacci number.",
            "test": "assert solution(7) == 13",
            "expected": "def solution(n):\n    if n <= 1:\n        return n\n    a, b = 0, 1\n    for _ in range(n-1):\n        a, b = b, a + b\n    return b\n"
        }
    ]

    for problem in problems:
        yield Task(
            id=problem["id"],
            prompt=problem["prompt"],
            metadata={"test": problem["test"]},
            expected_output=problem["expected"]
        )


def code_reset(task: Task, runtime: RuntimeContext) -> Observation:
    """Reset function: Initialize the coding environment."""
    content = f"""Problem: {task.prompt}

Your task is to write a Python function called 'solution' that solves this problem.

Available commands:
- write <code>: Write code to solution.py
- run: Execute the code
- test: Run the test case
- submit: Submit your solution

Current turn: 0
"""
    return Observation(content=content)


def code_step(action: str, runtime: RuntimeContext, state: EnvState) -> tuple[StepResult, EnvState]:
    """Step function: Execute coding actions."""
    # Parse action
    action = action.strip()

    # Get current task from state
    task_metadata = state.data.get("task_metadata", {})

    if action.startswith("write "):
        # Write code to file
        code = action[6:].strip()
        success = write_file(runtime, "/workspace/solution.py", code)

        if success:
            new_state = state.next_turn().with_data(code=code)
            obs = Observation(content=f"Code written to solution.py:\n{code}\n\nNext command?")
            return StepResult(obs, reward=0.1, done=False), new_state
        else:
            new_state = state.next_turn()
            obs = Observation(content="Failed to write code. Try again.")
            return StepResult(obs, reward=-0.1, done=False), new_state

    elif action == "run":
        # Execute the code
        result = execute_command(runtime, "python /workspace/solution.py")

        new_state = state.next_turn()
        if result.success:
            obs = Observation(content=f"Execution successful:\n{result.output}\n\nNext command?")
            return StepResult(obs, reward=0.1, done=False), new_state
        else:
            obs = Observation(content=f"Execution failed:\n{result.output}\n\nNext command?")
            return StepResult(obs, reward=-0.2, done=False), new_state

    elif action == "test":
        # Run test case
        test_code = task_metadata.get("test", "")
        if not test_code:
            new_state = state.next_turn()
            obs = Observation(content="No test case available.")
            return StepResult(obs, reward=0.0, done=False), new_state

        # Create test file
        test_script = f"""
from solution import solution

try:
    {test_code}
    print("TEST PASSED")
except AssertionError:
    print("TEST FAILED: Assertion error")
except Exception as e:
    print(f"TEST FAILED: {{type(e).__name__}}: {{e}}")
"""
        write_file(runtime, "/workspace/test.py", test_script)
        result = execute_command(runtime, "python /workspace/test.py")

        new_state = state.next_turn()
        if "TEST PASSED" in result.output:
            obs = Observation(content=f"Test passed! ✓\n{result.output}\n\nYou can submit now.")
            return StepResult(obs, reward=0.5, done=False, info={"test_passed": True}), new_state
        else:
            obs = Observation(content=f"Test failed:\n{result.output}\n\nTry again.")
            return StepResult(obs, reward=-0.2, done=False, info={"test_passed": False}), new_state

    elif action == "submit":
        # Submit solution - check if test passed
        test_passed = state.data.get("test_passed", False)

        new_state = state.next_turn()
        if test_passed:
            obs = Observation(content="Solution submitted successfully! Episode complete.")
            return StepResult(obs, reward=1.0, done=True, info={"success": True}), new_state
        else:
            obs = Observation(content="Cannot submit: tests have not passed. Run 'test' first.")
            return StepResult(obs, reward=-0.5, done=False), new_state

    else:
        # Unknown action
        new_state = state.next_turn()
        obs = Observation(content=f"Unknown command: {action}\n\nAvailable: write, run, test, submit")
        return StepResult(obs, reward=-0.1, done=False), new_state


def code_score(trajectory: Trajectory) -> float:
    """Score function: Score based on success and efficiency."""
    # Check if succeeded
    if trajectory.steps:
        last_step = trajectory.steps[-1]
        if last_step.info.get("success", False):
            # Successful submission
            base_score = 1.0
            # Bonus for efficiency (fewer steps)
            efficiency_bonus = max(0, 1.0 - (trajectory.length / 10))
            return base_score + efficiency_bonus

    # Failed or incomplete
    return trajectory.total_reward


# Create the environment
code_env = create_env(
    name="code_exec",
    runtime_fn=code_runtime,
    dataset_fn=code_dataset,
    reset_fn=code_reset,
    step_fn=code_step,
    score_fn=code_score,
    max_turns=10
)


# ==============================================================================
# Example 2: Math Problem Environment
# ==============================================================================

def math_runtime(task: Task) -> RuntimeConfig:
    """Simple Python runtime for math problems."""
    return DockerRuntimeConfig(image="python:3.11-slim", timeout=30)


def math_dataset() -> Iterator[Task]:
    """Generate math problems."""
    problems = [
        ("What is 15 + 27?", "42"),
        ("What is 8 * 7?", "56"),
        ("What is 100 / 4?", "25"),
    ]

    for i, (question, answer) in enumerate(problems):
        yield Task(
            id=f"math_{i}",
            prompt=question,
            expected_output=answer
        )


def math_reset(task: Task, runtime: RuntimeContext) -> Observation:
    """Present the math problem."""
    return Observation(content=f"Question: {task.prompt}\n\nProvide your answer:")


def math_step(action: str, runtime: RuntimeContext, state: EnvState) -> tuple[StepResult, EnvState]:
    """Check the answer."""
    # Get expected answer from state
    expected = state.data.get("expected_answer", "")

    # Clean up action
    answer = action.strip()

    # Check correctness
    new_state = state.next_turn()
    if answer == expected:
        obs = Observation(content="Correct! ✓")
        return StepResult(obs, reward=1.0, done=True), new_state
    else:
        obs = Observation(content=f"Incorrect. Try again. (Attempts: {state.turn + 1})")
        return StepResult(obs, reward=-0.1, done=False), new_state


math_env = create_env(
    name="math_qa",
    runtime_fn=math_runtime,
    dataset_fn=math_dataset,
    reset_fn=math_reset,
    step_fn=math_step,
    max_turns=3
)


# ==============================================================================
# Example Usage
# ==============================================================================

def demo_scripted_policy():
    """Demo: Run code environment with scripted policy."""
    print("=== Demo: Scripted Policy ===\n")

    # Create a scripted policy that solves the sum problem
    script = [
        "write def solution(a, b):\n    return a + b",
        "run",
        "test",
        "submit"
    ]
    policy = create_scripted_policy(script)

    # Get first task
    task = next(code_env.dataset_fn())

    # Create runtime manually to demonstrate
    from .runtime import create_runtime

    runtime_config = code_env.runtime_fn(task)
    runtime_ctx, cleanup = create_runtime(runtime_config)

    try:
        # Initialize state with task metadata
        initial_state = EnvState().with_data(task_metadata=task.metadata)

        # Run through steps manually for demo
        obs = code_env.reset_fn(task, runtime_ctx)
        print(f"Initial observation:\n{obs.content}\n")

        state = initial_state
        for i in range(min(len(script), code_env.max_turns)):
            action = script[i]
            print(f"Action {i+1}: {action}")

            result, state = code_env.step_fn(action, runtime_ctx, state)
            print(f"Observation: {result.observation.content}\n")
            print(f"Reward: {result.reward}\n")

            if result.done:
                print("Episode complete!")
                break
    finally:
        cleanup()


def demo_interactive():
    """Demo: Interactive episode with generator."""
    print("=== Demo: Interactive Episode ===\n")

    task = next(math_env.dataset_fn())
    print(f"Task: {task.prompt}")
    print(f"Expected: {task.expected_output}\n")

    # Create generator
    gen = run_episode_interactive(math_env, task)

    # Get initial observation
    obs = next(gen)
    print(f"Initial: {obs.content}\n")

    # Send wrong answer
    try:
        obs = gen.send("999")
        print(f"After wrong answer: {obs.content}\n")

        # Send correct answer
        obs = gen.send(task.expected_output)
        print(f"After correct answer: {obs.content}\n")
    except StopIteration as e:
        trajectory = e.value
        print(f"Trajectory complete!")
        print(f"Steps: {trajectory.length}")
        print(f"Total reward: {trajectory.total_reward}")


def demo_collection():
    """Demo: Collect multiple trajectories."""
    print("=== Demo: Trajectory Collection ===\n")

    # Simple policy that always answers "42"
    def simple_policy(obs, state):
        return "42"

    # Collect trajectories
    trajectories = collect_trajectories(math_env, simple_policy, num_episodes=3)

    for i, traj in enumerate(trajectories):
        print(f"Trajectory {i+1}:")
        print(f"  Task: {traj.task.prompt}")
        print(f"  Steps: {traj.length}")
        print(f"  Reward: {traj.total_reward}")
        print(f"  Score: {traj.final_score}\n")


def demo_evaluation():
    """Demo: Evaluate a policy."""
    print("=== Demo: Policy Evaluation ===\n")

    # Random policy
    random_policy = create_random_policy(["40", "41", "42", "43", "44"])

    metrics = evaluate_policy(math_env, random_policy, num_episodes=10)

    print("Random Policy Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.3f}")


if __name__ == "__main__":
    """
    Run this file to see demos of the functional RL framework.

    Note: Requires Docker to be installed and running.
    """
    print("Functional RL Environment Framework - Examples\n")
    print("=" * 60 + "\n")

    # Uncomment to run demos:
    # demo_scripted_policy()
    # demo_interactive()
    demo_collection()
    # demo_evaluation()
