"""Complete working examples of Protocol-based environments.

This module demonstrates how to implement environments using the Protocol approach.
No inheritance required - just implement the necessary methods!
"""

from typing import Iterator
import logging

from .types import (
    Task,
    Observation,
    StepResult,
    RuntimeConfig,
    RuntimeContext,
    Trajectory,
    DockerRuntimeConfig,
    DockerComposeRuntimeConfig,
    LocalRuntimeConfig,
    ServiceConfig,
)
from .protocols import Environment
from .runner import EpisodeRunner
from .runtime import RuntimeManager

logger = logging.getLogger(__name__)


class WebTestEnv:
    """Example: Web application testing environment.

    Uses Docker Compose to run a web app with database.
    Implements Environment protocol without inheritance!
    """

    # Required attributes
    name = "web_test"
    max_turns = 10

    def __init__(self, tasks: list[Task] | None = None):
        """Initialize the environment.

        Args:
            tasks: List of tasks (creates default if None)
        """
        self._tasks = tasks or self._create_default_tasks()
        self._current_runtime: RuntimeContext | None = None

    def _create_default_tasks(self) -> list[Task]:
        """Create default tasks for testing."""
        return [
            Task(
                id="test_homepage",
                description="Test that the homepage loads successfully",
                metadata={
                    "app_image": "nginx:alpine",
                    "db_image": "postgres:15",
                    "expected_status": 200,
                },
            ),
            Task(
                id="test_api",
                description="Test that the API endpoint returns valid JSON",
                metadata={
                    "app_image": "nginx:alpine",
                    "db_image": "postgres:15",
                    "endpoint": "/api/health",
                },
            ),
        ]

    # Implement RuntimeProvider
    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Get Docker Compose runtime for the task."""
        return DockerComposeRuntimeConfig(
            services={
                "app": ServiceConfig(
                    image=task.metadata.get("app_image", "nginx:alpine"),
                    ports={"8080": "80"},
                    environment={
                        "DATABASE_URL": "postgresql://postgres:password@db:5432/testdb"
                    },
                ),
                "db": ServiceConfig(
                    image=task.metadata.get("db_image", "postgres:15"),
                    environment={
                        "POSTGRES_PASSWORD": "password",
                        "POSTGRES_DB": "testdb",
                    },
                ),
            }
        )

    # Implement DatasetProvider
    def get_dataset(self) -> Iterator[Task]:
        """Get dataset of tasks."""
        return iter(self._tasks)

    # Implement Resettable
    def reset(self, task: Task, runtime: RuntimeContext) -> Observation:
        """Reset environment with a new task."""
        self._current_runtime = runtime
        logger.info(f"Reset environment with task: {task.id}")

        return Observation(
            output=f"Environment ready. Task: {task.description}",
            metadata={
                "task_id": task.id,
                "services": list(runtime.container_ids.keys()),
            },
            done=False,
        )

    # Implement Steppable
    def step(self, action: str, runtime: RuntimeContext) -> StepResult:
        """Execute action in the environment."""
        # For this example, we'll execute the action as a command
        # In a real environment, you'd parse and validate actions
        logger.info(f"Executing action: {action}")

        # Use RuntimeManager to execute command
        rm = RuntimeManager()
        try:
            stdout, stderr, returncode = rm.execute_command(runtime, action, timeout=10)

            done = "exit" in action.lower() or returncode == 0
            reward = 1.0 if returncode == 0 else 0.0

            observation = Observation(
                output=stdout if stdout else stderr,
                metadata={
                    "returncode": returncode,
                    "stderr": stderr,
                },
                done=done,
            )

            return StepResult(
                observation=observation,
                reward=reward,
                done=done,
                truncated=False,
                info={"action": action},
            )
        except Exception as e:
            return StepResult(
                observation=Observation(
                    output=f"Error: {e}",
                    metadata={"error": str(e)},
                    done=False,
                ),
                reward=0.0,
                done=False,
                truncated=False,
                info={"action": action, "error": str(e)},
            )

    # Implement Scorable
    def score(self, trajectory: Trajectory) -> float:
        """Score the trajectory."""
        if not trajectory.steps:
            return 0.0

        # Score based on successful steps
        successful_steps = sum(
            1 for _, obs in trajectory.steps
            if obs.metadata.get("returncode") == 0
        )

        return successful_steps / len(trajectory.steps)


class BashEnv:
    """Example: Simple bash command environment.

    Uses local runtime (no Docker).
    Implements Environment protocol.
    """

    # Required attributes
    name = "bash_env"
    max_turns = 5

    def __init__(self):
        """Initialize the environment."""
        self._tasks = [
            Task(
                id="list_files",
                description="List files in the current directory",
                metadata={"expected_command": "ls"},
            ),
            Task(
                id="show_date",
                description="Show the current date",
                metadata={"expected_command": "date"},
            ),
        ]

    # Implement RuntimeProvider
    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Get local runtime configuration."""
        return LocalRuntimeConfig(
            working_dir="/tmp",
            environment={"TASK_ID": task.id},
        )

    # Implement DatasetProvider
    def get_dataset(self) -> Iterator[Task]:
        """Get dataset of tasks."""
        return iter(self._tasks)

    # Implement Resettable
    def reset(self, task: Task, runtime: RuntimeContext) -> Observation:
        """Reset with new task."""
        return Observation(
            output=f"Ready to execute: {task.description}",
            metadata={"task_id": task.id},
            done=False,
        )

    # Implement Steppable
    def step(self, action: str, runtime: RuntimeContext) -> StepResult:
        """Execute bash command."""
        rm = RuntimeManager()
        stdout, stderr, returncode = rm.execute_command(runtime, action, timeout=5)

        observation = Observation(
            output=stdout if stdout else stderr,
            metadata={"returncode": returncode},
            done=returncode == 0 or "exit" in action,
        )

        return StepResult(
            observation=observation,
            reward=1.0 if returncode == 0 else 0.0,
            done=observation.done,
            truncated=False,
            info={},
        )

    # Implement Scorable
    def score(self, trajectory: Trajectory) -> float:
        """Score trajectory."""
        if not trajectory.steps:
            return 0.0

        # Final step must be successful
        _, final_obs = trajectory.steps[-1]
        return 1.0 if final_obs.metadata.get("returncode") == 0 else 0.0


class SimpleDockerEnv:
    """Example: Simple Docker container environment.

    Uses single Docker container.
    """

    # Required attributes
    name = "simple_docker"
    max_turns = 8

    def __init__(self):
        """Initialize the environment."""
        self._tasks = [
            Task(
                id="python_hello",
                description="Run a Python script that prints Hello World",
                metadata={"image": "python:3.11-slim"},
            ),
        ]

    # Implement RuntimeProvider
    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Get Docker runtime."""
        return DockerRuntimeConfig(
            image=task.metadata.get("image", "python:3.11-slim"),
            environment={"PYTHONUNBUFFERED": "1"},
        )

    # Implement DatasetProvider
    def get_dataset(self) -> Iterator[Task]:
        """Get dataset."""
        return iter(self._tasks)

    # Implement Resettable
    def reset(self, task: Task, runtime: RuntimeContext) -> Observation:
        """Reset with task."""
        return Observation(
            output=f"Docker container ready: {task.description}",
            metadata={"container_id": runtime.container_id},
            done=False,
        )

    # Implement Steppable
    def step(self, action: str, runtime: RuntimeContext) -> StepResult:
        """Execute command in container."""
        rm = RuntimeManager()
        stdout, stderr, returncode = rm.execute_command(runtime, action, timeout=10)

        observation = Observation(
            output=stdout or stderr,
            metadata={"returncode": returncode},
            done="exit" in action.lower(),
        )

        return StepResult(
            observation=observation,
            reward=1.0 if returncode == 0 else 0.0,
            done=observation.done,
            truncated=False,
            info={},
        )

    # Implement Scorable
    def score(self, trajectory: Trajectory) -> float:
        """Score trajectory."""
        if not trajectory.steps:
            return 0.0
        return sum(1 for _, obs in trajectory.steps if obs.metadata.get("returncode") == 0) / len(trajectory.steps)


def demo_protocol_checking():
    """Demonstrate protocol checking with isinstance."""
    print("\n=== Protocol Checking Demo ===\n")

    # Create instances
    web_env = WebTestEnv()
    bash_env = BashEnv()
    docker_env = SimpleDockerEnv()

    # Check protocol compliance using isinstance!
    envs = [web_env, bash_env, docker_env]

    for env in envs:
        print(f"\nChecking {env.__class__.__name__}:")
        print(f"  Implements Environment: {isinstance(env, Environment)}")
        print(f"  Name: {env.name}")
        print(f"  Max turns: {env.max_turns}")

        # Works because they implement the protocol!
        assert isinstance(env, Environment), f"{env.__class__.__name__} should implement Environment"
        print("  ✓ Protocol validation passed!")


def demo_episode_execution():
    """Demonstrate running episodes with different environments."""
    print("\n=== Episode Execution Demo ===\n")

    # Use the local BashEnv for quick demo
    env = BashEnv()

    # Create runner - works with ANY Environment protocol implementer!
    runner = EpisodeRunner(env)

    # Simple agent that executes the expected command
    def demo_agent(obs: Observation, turn: int) -> str:
        if turn == 0:
            return "ls -la"
        elif turn == 1:
            return "date"
        else:
            return "exit"

    print(f"Running episode with {env.name}...\n")

    # Run single episode
    task = Task(id="demo", description="Demo task", metadata={})
    trajectory = runner.run_episode(task, demo_agent, max_turns=3)

    print(f"\nEpisode completed!")
    print(f"  Turns: {len(trajectory.steps)}")
    print(f"  Final reward: {trajectory.final_reward}")
    print(f"\nSteps:")
    for i, (action, obs) in enumerate(trajectory.steps):
        print(f"  {i+1}. Action: {action.content[:50]}")
        print(f"     Output: {obs.output[:100]}")


def demo_mixed_protocols():
    """Demonstrate mixing different protocol implementations."""
    print("\n=== Mixed Protocol Demo ===\n")

    # All these classes implement Environment differently but work the same!
    environments = [
        WebTestEnv(),
        BashEnv(),
        SimpleDockerEnv(),
    ]

    print("All environments implement Environment protocol:\n")
    for env in environments:
        print(f"  {env.name:20s} - isinstance(env, Environment): {isinstance(env, Environment)}")

    print("\nNo inheritance required! Just implement the methods.")


if __name__ == "__main__":
    """Run all demos."""
    import sys

    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    print("=" * 60)
    print("Protocol-Based RL Environment Framework Demo")
    print("=" * 60)

    try:
        demo_protocol_checking()
        demo_mixed_protocols()

        # Only run execution demo if explicitly requested (requires runtime)
        if len(sys.argv) > 1 and sys.argv[1] == "--run":
            demo_episode_execution()
        else:
            print("\n(Skipping execution demo - run with --run to execute)")

    except Exception as e:
        logger.error(f"Demo failed: {e}", exc_info=True)
        sys.exit(1)

    print("\n" + "=" * 60)
    print("Demo completed successfully!")
    print("=" * 60)
