"""Example implementation: CodeExecutionEnv for multi-language code execution."""

import logging
import re
from typing import Iterator

import requests

from .base import BaseEnv
from .types import (
    RuntimeConfig,
    RuntimeContext,
    Task,
    Observation,
    StepResult,
    Trajectory,
    DockerRuntimeConfig,
)

logger = logging.getLogger(__name__)


class CodeExecutionEnv(BaseEnv):
    """Example environment for code execution tasks.

    This environment demonstrates:
    - Dynamic runtime selection based on task language
    - Multi-turn agentic code execution loops
    - Test-based evaluation
    - Trajectory scoring

    The environment expects tasks with:
    - metadata["language"]: "python", "javascript", or "rust"
    - test_cases: List of test cases to verify correctness
    - prompt: Description of what to implement

    Example task:
        ```python
        Task(
            id="fizzbuzz",
            prompt="Write a function that implements FizzBuzz",
            metadata={"language": "python"},
            test_cases=[
                {"input": "3", "expected": "Fizz"},
                {"input": "5", "expected": "Buzz"},
                {"input": "15", "expected": "FizzBuzz"},
            ]
        )
        ```
    """

    def __init__(self, max_steps: int = 10):
        """Initialize the code execution environment.

        Args:
            max_steps: Maximum number of steps per episode
        """
        self._max_steps = max_steps
        self._test_results = {}  # task_id -> test results

    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Get runtime configuration based on task language.

        Supports Python, JavaScript, and Rust with appropriate Docker images.
        """
        language = task.metadata.get("language", "python").lower()

        if language == "python":
            return DockerRuntimeConfig(
                image="python:3.11-slim",
                command=["python", "-m", "http.server", "8080"],
                ports={8080: 8080},
                environment={
                    "PYTHONUNBUFFERED": "1",
                },
                working_dir="/workspace",
            )

        elif language == "javascript":
            return DockerRuntimeConfig(
                image="node:20-slim",
                command=["node", "-e", "require('http').createServer((req,res)=>res.end('ok')).listen(8080)"],
                ports={8080: 8080},
                environment={
                    "NODE_ENV": "development",
                },
                working_dir="/workspace",
            )

        elif language == "rust":
            return DockerRuntimeConfig(
                image="rust:1.75-slim",
                command=["python3", "-m", "http.server", "8080"],
                ports={8080: 8080},
                working_dir="/workspace",
            )

        else:
            raise ValueError(f"Unsupported language: {language}")

    def get_dataset(self) -> Iterator[Task]:
        """Generate example coding tasks.

        Yields a variety of tasks across different languages.
        """
        # Python FizzBuzz
        yield Task(
            id="python-fizzbuzz",
            prompt=(
                "Write a Python function called 'fizzbuzz(n)' that returns:\n"
                "- 'Fizz' if n is divisible by 3\n"
                "- 'Buzz' if n is divisible by 5\n"
                "- 'FizzBuzz' if n is divisible by both\n"
                "- The number as a string otherwise"
            ),
            metadata={"language": "python", "difficulty": "easy"},
            test_cases=[
                {"input": 3, "expected": "Fizz"},
                {"input": 5, "expected": "Buzz"},
                {"input": 15, "expected": "FizzBuzz"},
                {"input": 7, "expected": "7"},
            ],
        )

        # JavaScript sum array
        yield Task(
            id="js-sum-array",
            prompt=(
                "Write a JavaScript function called 'sumArray(arr)' that "
                "returns the sum of all numbers in an array."
            ),
            metadata={"language": "javascript", "difficulty": "easy"},
            test_cases=[
                {"input": [1, 2, 3], "expected": 6},
                {"input": [10, -5, 3], "expected": 8},
                {"input": [], "expected": 0},
            ],
        )

        # Python palindrome check
        yield Task(
            id="python-palindrome",
            prompt=(
                "Write a Python function called 'is_palindrome(s)' that returns "
                "True if the string s is a palindrome (case-insensitive), False otherwise."
            ),
            metadata={"language": "python", "difficulty": "easy"},
            test_cases=[
                {"input": "racecar", "expected": True},
                {"input": "hello", "expected": False},
                {"input": "A man a plan a canal Panama", "expected": True},
            ],
        )

    def reset(self, task: Task, runtime_ctx: RuntimeContext) -> Observation:
        """Initialize the episode with the task prompt.

        Sets up the initial state and returns the task prompt.
        """
        # Clear any previous test results
        self._test_results[task.id] = {
            "tests_passed": 0,
            "tests_total": len(task.test_cases),
            "attempts": 0,
        }

        # Create initial observation with task description
        observation_text = f"""
Task: {task.prompt}

Language: {task.metadata.get('language', 'python')}
Test Cases: {len(task.test_cases)}

Write your code implementation. The system will run it against the test cases.

You can:
1. Submit code for execution
2. Request test results
3. Iterate on your solution

Your code will be evaluated against {len(task.test_cases)} test cases.
        """.strip()

        return Observation(
            content=observation_text,
            metadata={
                "task_id": task.id,
                "language": task.metadata.get("language"),
                "test_count": len(task.test_cases),
            },
        )

    def step(self, action: str, runtime_ctx: RuntimeContext) -> StepResult:
        """Execute code and evaluate against test cases.

        The action should be code to execute. This method simulates execution
        and testing in a real environment.

        Since we're using simple HTTP servers in the Docker containers for this
        example, we simulate code execution and testing here. In a real implementation,
        you would send the code to the runtime for actual execution.
        """
        # Get task_id from runtime context
        task_id = runtime_ctx.task_id

        if task_id not in self._test_results:
            return StepResult(
                observation=Observation(
                    content="Error: No active task. Please reset first.",
                    error="No active task",
                ),
                done=True,
                reward=0.0,
            )

        # Increment attempt counter
        self._test_results[task_id]["attempts"] += 1

        # Simulate code execution and testing
        # In a real implementation, this would:
        # 1. Send code to runtime container
        # 2. Execute code in isolated environment
        # 3. Run test cases
        # 4. Collect results

        # For this example, we simulate by checking if code looks reasonable
        tests_passed = self._simulate_testing(action, runtime_ctx)
        tests_total = self._test_results[task_id]["tests_total"]
        self._test_results[task_id]["tests_passed"] = tests_passed

        # Calculate reward
        pass_rate = tests_passed / tests_total if tests_total > 0 else 0
        reward = pass_rate

        # Check if task is complete
        done = tests_passed == tests_total

        # Create observation with results
        observation_text = f"""
Execution Results:
Tests Passed: {tests_passed}/{tests_total}
Pass Rate: {pass_rate:.1%}

{'✓ All tests passed!' if done else '✗ Some tests failed. Try again.'}

Attempts: {self._test_results[task_id]['attempts']}
        """.strip()

        return StepResult(
            observation=Observation(
                content=observation_text,
                metadata={
                    "tests_passed": tests_passed,
                    "tests_total": tests_total,
                    "pass_rate": pass_rate,
                },
            ),
            done=done,
            reward=reward,
            info={
                "attempts": self._test_results[task_id]["attempts"],
                "tests_passed": tests_passed,
                "tests_total": tests_total,
            },
        )

    def score(self, trajectory: Trajectory) -> float:
        """Score a trajectory based on success and efficiency.

        Scoring criteria:
        - 1.0 if all tests pass on first attempt
        - 0.8 if all tests pass on second attempt
        - 0.6 if all tests pass on third or later attempt
        - 0.0 to 0.5 based on partial test passage if never complete

        Args:
            trajectory: The completed trajectory

        Returns:
            Score between 0.0 and 1.0
        """
        if not trajectory.steps:
            return 0.0

        # Check if task was completed
        final_step = trajectory.steps[-1]
        completed = final_step.done

        if completed:
            # Success! Score based on number of attempts
            num_attempts = len(trajectory.steps)

            if num_attempts == 1:
                return 1.0  # Perfect score
            elif num_attempts == 2:
                return 0.8  # Good score
            elif num_attempts == 3:
                return 0.6  # Okay score
            else:
                # Diminishing returns for more attempts
                return max(0.5, 0.6 - (num_attempts - 3) * 0.05)
        else:
            # Partial credit based on best test passage rate
            best_pass_rate = 0.0
            for step in trajectory.steps:
                tests_passed = step.info.get("tests_passed", 0)
                tests_total = step.info.get("tests_total", 1)
                pass_rate = tests_passed / tests_total
                best_pass_rate = max(best_pass_rate, pass_rate)

            # Scale to 0.0-0.5 range for incomplete solutions
            return best_pass_rate * 0.5

    def on_runtime_ready(self, task: Task, runtime_ctx: RuntimeContext) -> None:
        """Setup hook called when runtime is ready.

        This could be used to install dependencies, setup the workspace, etc.
        """
        logger.info(
            f"Runtime ready for task {task.id} "
            f"(language: {task.metadata.get('language')})"
        )

        # In a real implementation, you might:
        # - Install required packages
        # - Setup test framework
        # - Initialize workspace
        # - Load test cases into runtime

    def on_episode_end(
        self, task: Task, trajectory: Trajectory, runtime_ctx: RuntimeContext
    ) -> None:
        """Cleanup hook called after episode completes.

        This could be used to collect logs, save artifacts, etc.
        """
        score = self.score(trajectory)
        logger.info(
            f"Episode ended for task {task.id}: "
            f"steps={len(trajectory.steps)}, score={score:.2f}"
        )

        # Add score to trajectory metadata
        trajectory.metadata["final_score"] = score
        trajectory.metadata["runtime_type"] = runtime_ctx.runtime_type

        # Cleanup test results
        if task.id in self._test_results:
            del self._test_results[task.id]

    def get_max_steps(self) -> int:
        """Get maximum number of steps per episode."""
        return self._max_steps

    def _simulate_testing(self, code: str, runtime_ctx: RuntimeContext) -> int:
        """Simulate running tests against the code.

        In a real implementation, this would execute the code in the runtime
        and run actual test cases. For this example, we use heuristics.

        Args:
            code: The code to test
            runtime_ctx: Runtime context

        Returns:
            Number of tests passed
        """
        task_id = runtime_ctx.task_id

        # Simple heuristic: check for key patterns
        # In reality, you'd execute the code and run tests

        if "fizzbuzz" in task_id.lower():
            # Check for fizzbuzz implementation
            has_function = "def fizzbuzz" in code or "function fizzbuzz" in code
            has_fizz = "Fizz" in code
            has_buzz = "Buzz" in code
            has_logic = "%" in code or "mod" in code

            if has_function and has_fizz and has_buzz and has_logic:
                return 4  # All tests pass
            elif has_function and (has_fizz or has_buzz):
                return 2  # Partial implementation
            else:
                return 0

        elif "sum" in task_id.lower():
            # Check for sum implementation
            has_function = "function sumArray" in code or "const sumArray" in code
            has_reduce = "reduce" in code
            has_sum = "sum" in code.lower()

            if has_function and (has_reduce or has_sum):
                return 3  # All tests pass
            elif has_function:
                return 1  # Partial implementation
            else:
                return 0

        elif "palindrome" in task_id.lower():
            # Check for palindrome implementation
            has_function = "def is_palindrome" in code
            has_reverse = "reverse" in code or "[::-1]" in code
            has_lower = "lower" in code

            if has_function and has_reverse:
                return 3 if has_lower else 2
            elif has_function:
                return 1
            else:
                return 0

        # Default: assume some tests pass based on code length
        return min(len(code) // 100, self._test_results[task_id]["tests_total"])


# Example usage and testing
if __name__ == "__main__":
    """
    Example of how to use the CodeExecutionEnv.

    This shows both local usage and server deployment.
    """
    import sys

    logging.basicConfig(level=logging.INFO)

    # Create environment
    env = CodeExecutionEnv(max_steps=5)

    print("=" * 60)
    print("CodeExecutionEnv Example")
    print("=" * 60)

    # Show available tasks
    print("\nAvailable tasks:")
    tasks = list(env.get_dataset())
    for i, task in enumerate(tasks, 1):
        print(f"{i}. {task.id} ({task.metadata.get('language')})")

    # Example: Simulate running a task locally (without actual Docker)
    print("\n" + "=" * 60)
    print("Simulated Episode Example")
    print("=" * 60)

    task = tasks[0]  # FizzBuzz task
    print(f"\nTask: {task.id}")
    print(f"Prompt: {task.prompt}")

    # Simulate runtime context (in real usage, RuntimeManager creates this)
    from .types import RuntimeContext

    runtime_ctx = RuntimeContext(
        task_id=task.id,
        runtime_type="docker",
        container_id="simulated",
        main_url="http://localhost:8080",
    )

    # Reset
    obs = env.reset(task, runtime_ctx)
    print(f"\nInitial Observation:\n{obs.content}")

    # Simulate agent attempts
    attempts = [
        # First attempt - incomplete
        """
def fizzbuzz(n):
    if n % 3 == 0:
        return 'Fizz'
    return str(n)
        """,
        # Second attempt - complete
        """
def fizzbuzz(n):
    if n % 15 == 0:
        return 'FizzBuzz'
    if n % 3 == 0:
        return 'Fizz'
    if n % 5 == 0:
        return 'Buzz'
    return str(n)
        """,
    ]

    from .types import Trajectory

    trajectory = Trajectory(task=task, initial_observation=obs)

    for i, code in enumerate(attempts, 1):
        print(f"\n--- Attempt {i} ---")
        print(f"Code:\n{code}")

        result = env.step(code, runtime_ctx)
        trajectory.add_step(code, result)

        print(f"\nResult:\n{result.observation.content}")
        print(f"Reward: {result.reward:.2f}")
        print(f"Done: {result.done}")

        if result.done:
            break

    # Score trajectory
    score = env.score(trajectory)
    print(f"\n{'=' * 60}")
    print(f"Final Score: {score:.2f}")
    print(f"Total Steps: {len(trajectory.steps)}")
    print(f"Total Reward: {trajectory.total_reward():.2f}")

    # Example: Starting as server
    if "--server" in sys.argv:
        print("\n" + "=" * 60)
        print("Starting FastAPI Server")
        print("=" * 60)

        from .server import create_server

        app = create_server(CodeExecutionEnv)

        print("\nServer created! Run with:")
        print("  uvicorn example:app --reload")
        print("\nOr import and use programmatically:")
        print("  from example import app")
