"""Complete working example using the decorator-based RL environment framework."""

import json
from pathlib import Path
from typing import Generator

from .decorators import env, runtime, dataset, reset, step, score, on_ready, on_end
from .types import (
    Action,
    ActionType,
    DockerRuntimeConfig,
    DockerComposeRuntimeConfig,
    Observation,
    RuntimeConfig,
    RuntimeContext,
    StepResult,
    Task,
    Trajectory,
)


@env(
    name="code_execution",
    max_turns=5,
    description="Environment for executing and testing code",
    version="1.0.0",
    tags=["code", "execution", "python"],
    author="RL Team",
)
class CodeExecutionEnv:
    """Environment for code execution tasks with Docker runtime."""

    def __init__(self):
        self.current_code = ""
        self.test_results = []

    @runtime
    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Configure runtime based on task requirements."""
        language = task.metadata.get("language", "python")

        if language == "python":
            return DockerRuntimeConfig(
                image="python",
                tag="3.11-slim",
                working_dir="/workspace",
                environment={"PYTHONPATH": "/workspace"},
            )
        elif language == "node":
            return DockerRuntimeConfig(
                image="node",
                tag="18-alpine",
                working_dir="/workspace",
            )
        else:
            # Default to Python
            return DockerRuntimeConfig(
                image="python",
                tag="3.11-slim",
                working_dir="/workspace",
            )

    @dataset
    def load_tasks(self) -> Generator[Task, None, None]:
        """Load tasks from dataset."""
        # Example tasks
        tasks = [
            {
                "id": "task_001",
                "prompt": "Write a Python function to compute the factorial of a number",
                "metadata": {"language": "python", "difficulty": "easy"},
                "test_cases": [
                    {"input": 5, "expected": 120},
                    {"input": 0, "expected": 1},
                    {"input": 1, "expected": 1},
                ],
            },
            {
                "id": "task_002",
                "prompt": "Write a Python function to check if a string is a palindrome",
                "metadata": {"language": "python", "difficulty": "easy"},
                "test_cases": [
                    {"input": "racecar", "expected": True},
                    {"input": "hello", "expected": False},
                    {"input": "a", "expected": True},
                ],
            },
            {
                "id": "task_003",
                "prompt": "Write a Python function to find the nth Fibonacci number",
                "metadata": {"language": "python", "difficulty": "medium"},
                "test_cases": [
                    {"input": 0, "expected": 0},
                    {"input": 1, "expected": 1},
                    {"input": 10, "expected": 55},
                ],
            },
        ]

        for task_data in tasks:
            yield Task(
                id=task_data["id"],
                prompt=task_data["prompt"],
                metadata=task_data["metadata"],
                test_cases=task_data["test_cases"],
            )

    @on_ready
    def setup(self, runtime_ctx: RuntimeContext) -> None:
        """Set up the runtime environment."""
        # Install any required packages
        result = runtime_ctx.exec_command("pip install pytest pytest-json-report")
        if not result["success"]:
            print(f"Warning: Failed to install pytest: {result['error']}")

    @reset
    def initialize(self, task: Task, runtime_ctx: RuntimeContext) -> Observation:
        """Initialize the environment for a new episode."""
        self.current_code = ""
        self.test_results = []

        # Create initial prompt
        prompt = f"""Task: {task.prompt}

You are in a Python code execution environment. You can:
1. Write code using the WRITE action
2. Execute code using the EXECUTE action
3. Submit your solution using the SUBMIT action

Test cases will be automatically run when you submit.
You have {5} turns to complete the task.

What would you like to do?"""

        return Observation(
            content=prompt,
            metadata={"task_id": task.id, "turn": 0},
        )

    @step
    def execute(self, action: Action, runtime_ctx: RuntimeContext) -> StepResult:
        """Execute an action in the environment."""
        if action.type == ActionType.WRITE:
            return self._handle_write(action, runtime_ctx)
        elif action.type == ActionType.EXECUTE:
            return self._handle_execute(action, runtime_ctx)
        elif action.type == ActionType.SUBMIT:
            return self._handle_submit(action, runtime_ctx)
        elif action.type == ActionType.READ:
            return self._handle_read(action, runtime_ctx)
        else:
            return StepResult(
                observation=Observation(
                    content=f"Unknown action type: {action.type}",
                    metadata={"error": True},
                ),
                reward=-0.1,
                done=False,
            )

    def _handle_write(self, action: Action, runtime_ctx: RuntimeContext) -> StepResult:
        """Handle writing code to a file."""
        filename = action.metadata.get("filename", "solution.py")
        self.current_code = action.content

        try:
            runtime_ctx.write_file(f"/workspace/{filename}", action.content)
            return StepResult(
                observation=Observation(
                    content=f"Code written to {filename}:\n{action.content}",
                    metadata={"filename": filename},
                ),
                reward=0.1,
                done=False,
            )
        except Exception as e:
            return StepResult(
                observation=Observation(
                    content=f"Error writing file: {str(e)}",
                    metadata={"error": True},
                ),
                reward=-0.1,
                done=False,
            )

    def _handle_execute(self, action: Action, runtime_ctx: RuntimeContext) -> StepResult:
        """Handle executing code."""
        command = action.content
        result = runtime_ctx.exec_command(command, workdir="/workspace")

        reward = 0.1 if result["success"] else -0.1

        return StepResult(
            observation=Observation(
                content=f"Command: {command}\n\nOutput:\n{result['output']}\n\nError:\n{result['error']}",
                metadata={
                    "exit_code": result["exit_code"],
                    "success": result["success"],
                },
            ),
            reward=reward,
            done=False,
        )

    def _handle_read(self, action: Action, runtime_ctx: RuntimeContext) -> StepResult:
        """Handle reading a file."""
        filename = action.content or action.metadata.get("filename", "solution.py")

        try:
            content = runtime_ctx.read_file(f"/workspace/{filename}")
            return StepResult(
                observation=Observation(
                    content=f"Content of {filename}:\n{content}",
                    metadata={"filename": filename},
                ),
                reward=0.0,
                done=False,
            )
        except Exception as e:
            return StepResult(
                observation=Observation(
                    content=f"Error reading file: {str(e)}",
                    metadata={"error": True},
                ),
                reward=0.0,
                done=False,
            )

    def _handle_submit(self, action: Action, runtime_ctx: RuntimeContext) -> StepResult:
        """Handle submitting the solution for evaluation."""
        # For this example, we'll just check if the code exists
        if not self.current_code:
            return StepResult(
                observation=Observation(
                    content="No code has been written yet. Please write code first.",
                    metadata={"error": True},
                ),
                reward=-0.5,
                done=True,
                info={"success": False},
            )

        # Try to execute a simple test
        test_result = runtime_ctx.exec_command(
            "python /workspace/solution.py", workdir="/workspace"
        )

        success = test_result["success"]
        reward = 1.0 if success else 0.0

        return StepResult(
            observation=Observation(
                content=f"Solution submitted!\n\nExecution result:\n{test_result['output']}\n\nErrors:\n{test_result['error']}",
                metadata={
                    "submitted": True,
                    "success": success,
                },
            ),
            reward=reward,
            done=True,
            info={"success": success},
        )

    @score
    def evaluate(self, trajectory: Trajectory) -> float:
        """Evaluate the trajectory and return a score."""
        # Base score on success and number of turns
        if trajectory.success:
            # Bonus for completing in fewer turns
            turn_penalty = len(trajectory.steps) * 0.05
            return max(0.0, 1.0 - turn_penalty)
        else:
            # Partial credit for trying
            return 0.1 * len(trajectory.steps) / 5

    @on_end
    def cleanup(self, trajectory: Trajectory) -> None:
        """Clean up after episode ends."""
        print(f"Episode ended: Task {trajectory.task.id}")
        print(f"  Success: {trajectory.success}")
        print(f"  Total reward: {trajectory.total_reward}")
        print(f"  Steps: {len(trajectory.steps)}")


@env(
    name="web_service_test",
    max_turns=10,
    description="Environment for testing web services with Docker Compose",
    version="1.0.0",
    tags=["web", "api", "docker-compose"],
)
class WebServiceEnv:
    """Environment for web service testing with Docker Compose."""

    @runtime
    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Configure Docker Compose runtime."""
        compose_content = """version: '3.8'
services:
  app:
    image: python:3.11-slim
    working_dir: /app
    command: tail -f /dev/null
    volumes:
      - ./app:/app
    environment:
      - FLASK_APP=app.py
"""
        # In a real scenario, you'd write this to a file
        return DockerComposeRuntimeConfig(
            compose_file="docker-compose.yml",
            services=["app"],
            project_name=f"webtest-{task.id}",
        )

    @dataset
    def load_tasks(self) -> Generator[Task, None, None]:
        """Load web service test tasks."""
        yield Task(
            id="web_001",
            prompt="Create a simple Flask API with a /health endpoint",
            metadata={"framework": "flask"},
        )

    @reset
    def initialize(self, task: Task, runtime_ctx: RuntimeContext) -> Observation:
        """Initialize web service testing environment."""
        return Observation(
            content=f"Web service testing environment ready.\nTask: {task.prompt}",
            metadata={"task_id": task.id},
        )

    @step
    def execute(self, action: Action, runtime_ctx: RuntimeContext) -> StepResult:
        """Execute action in web service environment."""
        if action.type == ActionType.EXECUTE:
            result = runtime_ctx.exec_command(action.content)
            return StepResult(
                observation=Observation(content=result["output"]),
                reward=0.1 if result["success"] else -0.1,
                done=False,
            )
        else:
            return StepResult(
                observation=Observation(content=f"Action {action.type} executed"),
                reward=0.0,
                done=False,
            )

    @score
    def evaluate(self, trajectory: Trajectory) -> float:
        """Evaluate web service trajectory."""
        return trajectory.total_reward


# Example usage function
def run_example():
    """Run an example episode with the CodeExecutionEnv."""
    from .registry import get_environment
    from .runtime import RuntimeManager

    # Get environment
    env_def = get_environment("code_execution")
    if not env_def:
        print("Environment not found!")
        return

    # Create environment instance
    env = env_def.create_instance()

    # Create a task
    task = Task(
        id="example_task",
        prompt="Write a function to add two numbers",
        metadata={"language": "python"},
    )

    # Create runtime
    runtime_manager = RuntimeManager()
    runtime_config = env_def.runtime_method(env, task)
    runtime_ctx = runtime_manager.create_runtime(runtime_config, task.id)

    try:
        # Call on_ready if defined
        if env_def.on_ready_method:
            env_def.on_ready_method(env, runtime_ctx)

        # Reset environment
        observation = env_def.reset_method(env, task, runtime_ctx)
        print(f"Initial observation:\n{observation.content}\n")

        # Create a trajectory
        trajectory = Trajectory(task=task)

        # Take some actions
        actions = [
            Action(
                type=ActionType.WRITE,
                content="def add(a, b):\n    return a + b\n\nif __name__ == '__main__':\n    print(add(2, 3))",
                metadata={"filename": "solution.py"},
            ),
            Action(
                type=ActionType.EXECUTE,
                content="python solution.py",
            ),
            Action(
                type=ActionType.SUBMIT,
                content="submit",
            ),
        ]

        for i, action in enumerate(actions):
            print(f"\n--- Turn {i + 1} ---")
            print(f"Action: {action.type.value} - {action.content[:50]}...")

            result = env_def.step_method(env, action, runtime_ctx)
            trajectory.add_step(action, result)

            print(f"Observation: {result.observation.content[:100]}...")
            print(f"Reward: {result.reward}")
            print(f"Done: {result.done}")

            if result.done:
                break

        # Call on_end if defined
        if env_def.on_end_method:
            env_def.on_end_method(env, trajectory)

        # Score the trajectory
        score = env_def.score_method(env, trajectory)
        print(f"\n=== Episode Complete ===")
        print(f"Final score: {score}")
        print(f"Total reward: {trajectory.total_reward}")
        print(f"Success: {trajectory.success}")

    finally:
        # Cleanup
        runtime_manager.cleanup_runtime(runtime_ctx)


if __name__ == "__main__":
    run_example()
