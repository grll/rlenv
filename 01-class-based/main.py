#!/usr/bin/env python3
"""
Demo script for the RL Environment Framework (Class-Based).

This script demonstrates:
1. Creating a custom environment
2. Running episodes locally (simulated)
3. Using the HTTP server/client
4. Working with the CodeExecutionEnv example
"""

import logging
import sys
from typing import Iterator

from src.rlenv_class_based import (
    BaseEnv,
    Task,
    Observation,
    StepResult,
    Trajectory,
    RuntimeContext,
    DockerRuntimeConfig,
    CodeExecutionEnv,
    create_server,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SimpleEnv(BaseEnv):
    """
    Simple example environment for demonstration.

    This environment simulates a simple Q&A task without needing Docker.
    """

    def get_runtime(self, task: Task) -> DockerRuntimeConfig:
        """For this simple example, we specify a runtime but won't actually use it."""
        return DockerRuntimeConfig(
            image="python:3.11-slim",
            ports={8080: 8080},
        )

    def get_dataset(self) -> Iterator[Task]:
        """Generate simple Q&A tasks."""
        tasks = [
            Task(
                id="qa-1",
                prompt="What is 2 + 2?",
                metadata={"answer": "4", "type": "math"},
            ),
            Task(
                id="qa-2",
                prompt="What is the capital of France?",
                metadata={"answer": "Paris", "type": "geography"},
            ),
            Task(
                id="qa-3",
                prompt="What is the color of the sky?",
                metadata={"answer": "blue", "type": "general"},
            ),
        ]
        yield from tasks

    def reset(self, task: Task, runtime_ctx: RuntimeContext) -> Observation:
        """Reset with the task prompt."""
        return Observation(
            content=f"Question: {task.prompt}\nPlease provide your answer.",
            metadata={"task_id": task.id},
        )

    def step(self, action: str, runtime_ctx: RuntimeContext) -> StepResult:
        """Check if the answer is correct."""
        # In a real implementation, you'd use the runtime
        # Here we simulate by checking against task metadata

        # For simulation, we need to get the task
        # In a real scenario, the runtime would handle this
        task_id = runtime_ctx.task_id

        # Simple mock: check if action contains the expected answer
        # This is just for demonstration
        is_correct = len(action.strip()) > 0  # Any non-empty answer passes for demo

        return StepResult(
            observation=Observation(
                content=f"You answered: {action}\n{'Correct!' if is_correct else 'Incorrect.'}",
            ),
            done=is_correct,
            reward=1.0 if is_correct else 0.0,
            info={"answer_length": len(action)},
        )

    def score(self, trajectory: Trajectory) -> float:
        """Score based on correctness and number of attempts."""
        if not trajectory.steps:
            return 0.0

        # Check if completed
        if trajectory.steps[-1].done:
            # Reward completing in fewer steps
            num_steps = len(trajectory.steps)
            if num_steps == 1:
                return 1.0
            elif num_steps == 2:
                return 0.8
            else:
                return 0.6
        else:
            return 0.0


def demo_simple_env():
    """Demonstrate SimpleEnv with simulated runtime."""
    logger.info("=" * 60)
    logger.info("Demo 1: Simple Environment (Simulated)")
    logger.info("=" * 60)

    env = SimpleEnv()

    # Get first task
    task = next(env.get_dataset())
    logger.info(f"Task: {task.id} - {task.prompt}")

    # Create simulated runtime context (no actual Docker)
    runtime_ctx = RuntimeContext(
        task_id=task.id,
        runtime_type="docker",
        container_id="simulated-123",
        main_url="http://localhost:8080",
    )

    # Reset
    obs = env.reset(task, runtime_ctx)
    logger.info(f"Initial observation: {obs.content}")

    # Simulate agent response
    action = "4"  # Answer to "What is 2 + 2?"
    logger.info(f"Agent action: {action}")

    # Step
    result = env.step(action, runtime_ctx)
    logger.info(f"Result: {result.observation.content}")
    logger.info(f"Done: {result.done}, Reward: {result.reward}")

    # Create trajectory
    trajectory = Trajectory(task=task, initial_observation=obs)
    trajectory.add_step(action, result)

    # Score
    score = env.score(trajectory)
    logger.info(f"Final score: {score}")


def demo_code_execution_env():
    """Demonstrate CodeExecutionEnv."""
    logger.info("\n" + "=" * 60)
    logger.info("Demo 2: Code Execution Environment")
    logger.info("=" * 60)

    env = CodeExecutionEnv(max_steps=5)

    # Get first task
    task = next(env.get_dataset())
    logger.info(f"Task: {task.id}")
    logger.info(f"Prompt: {task.prompt}")
    logger.info(f"Language: {task.metadata.get('language')}")
    logger.info(f"Test cases: {len(task.test_cases)}")

    # Create simulated runtime context
    runtime_ctx = RuntimeContext(
        task_id=task.id,
        runtime_type="docker",
        container_id="simulated-code-exec",
        main_url="http://localhost:8080",
    )

    # Reset
    obs = env.reset(task, runtime_ctx)
    logger.info(f"\nInitial observation:\n{obs.content}")

    # Simulate two attempts
    attempts = [
        # First attempt - incomplete (only handles Fizz)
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

    trajectory = Trajectory(task=task, initial_observation=obs)

    for i, code in enumerate(attempts, 1):
        logger.info(f"\n--- Attempt {i} ---")
        logger.info(f"Code submitted:\n{code}")

        result = env.step(code, runtime_ctx)
        trajectory.add_step(code, result)

        logger.info(f"\nResult:\n{result.observation.content}")
        logger.info(f"Reward: {result.reward:.2f}")

        if result.done:
            logger.info("Task completed!")
            break

    # Score
    score = env.score(trajectory)
    logger.info(f"\n{'=' * 60}")
    logger.info(f"Final Score: {score:.2f}")
    logger.info(f"Total Steps: {len(trajectory.steps)}")
    logger.info(f"Total Reward: {trajectory.total_reward():.2f}")


def demo_server():
    """Show how to create a server."""
    logger.info("\n" + "=" * 60)
    logger.info("Demo 3: Creating HTTP Server")
    logger.info("=" * 60)

    # Create server from SimpleEnv
    app = create_server(SimpleEnv)

    logger.info("FastAPI server created!")
    logger.info("\nTo run the server:")
    logger.info("  uvicorn main:app --reload")
    logger.info("\nOr programmatically:")
    logger.info("  import uvicorn")
    logger.info("  uvicorn.run(app, host='0.0.0.0', port=8000)")
    logger.info("\nAPI endpoints available:")
    logger.info("  GET  /health")
    logger.info("  POST /reset")
    logger.info("  POST /step")
    logger.info("  GET  /trajectory/{task_id}")
    logger.info("  POST /trajectory/score")
    logger.info("  POST /cleanup/{task_id}")

    return app


def show_usage():
    """Show usage examples."""
    logger.info("\n" + "=" * 60)
    logger.info("Usage Examples")
    logger.info("=" * 60)

    logger.info("\n1. Run demos:")
    logger.info("   python main.py")

    logger.info("\n2. Start HTTP server:")
    logger.info("   python main.py --server")
    logger.info("   Then: uvicorn main:app --reload")

    logger.info("\n3. Use in your code:")
    logger.info("""
from rlenv_class_based import BaseEnv, Task, Observation, StepResult

class MyEnv(BaseEnv):
    def get_runtime(self, task):
        return DockerRuntimeConfig(image="python:3.11")

    def get_dataset(self):
        yield Task(id="1", prompt="Hello")

    def reset(self, task, runtime):
        return Observation(content=task.prompt)

    def step(self, action, runtime):
        return StepResult(
            observation=Observation(content="Done"),
            done=True,
            reward=1.0
        )

    def score(self, trajectory):
        return 1.0 if trajectory.steps[-1].done else 0.0
    """)


def main():
    """Main entry point."""
    if "--help" in sys.argv or "-h" in sys.argv:
        show_usage()
        return

    if "--server" in sys.argv:
        # Create and return app for uvicorn
        app = demo_server()
        logger.info("\nServer app created. Import 'app' from this module to run it.")
        logger.info("Example: uvicorn main:app --reload")
        return app

    # Run demos
    logger.info("RL Environment Framework - Class-Based Implementation")
    logger.info("Demo Script")

    try:
        demo_simple_env()
        demo_code_execution_env()
        demo_server()
        show_usage()

        logger.info("\n" + "=" * 60)
        logger.info("All demos completed successfully!")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"Error running demos: {e}", exc_info=True)
        sys.exit(1)


# Create app for uvicorn
app = None
if "--server" in sys.argv:
    app = create_server(SimpleEnv)


if __name__ == "__main__":
    main()
