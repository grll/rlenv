"""HTTP client for remote RL environments."""

import logging
from typing import Optional

import requests

from .types import Task, Observation, StepResult, Trajectory

logger = logging.getLogger(__name__)


class RemoteEnvClient:
    """Client for interacting with remote RL environments over HTTP.

    This client provides a clean interface to interact with environments
    served by the FastAPI server. It handles serialization/deserialization
    and provides the same interface as BaseEnv.

    Example:
        ```python
        client = RemoteEnvClient("http://localhost:8000")

        # Check health
        health = client.health()
        print(f"Server is {health['status']}")

        # Reset with a task
        task = Task(id="1", prompt="Write hello world")
        observation = client.reset(task)

        # Take steps
        result = client.step("print('hello world')", task.id)

        # Get trajectory
        trajectory = client.get_trajectory(task.id)

        # Score trajectory
        score = client.score_trajectory(trajectory)

        # Cleanup
        client.cleanup(task.id)
        ```
    """

    def __init__(self, base_url: str, timeout: int = 30):
        """Initialize the remote environment client.

        Args:
            base_url: Base URL of the environment server (e.g., http://localhost:8000)
            timeout: Request timeout in seconds
        """
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def health(self) -> dict:
        """Check server health.

        Returns:
            Health status dictionary

        Raises:
            requests.RequestException: If the request fails
        """
        response = self.session.get(
            f"{self.base_url}/health",
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def reset(self, task: Task) -> tuple[Observation, dict]:
        """Reset the environment with a new task.

        Args:
            task: The task to initialize the episode with

        Returns:
            Tuple of (initial observation, runtime context dictionary)

        Raises:
            requests.RequestException: If the request fails
        """
        response = self.session.post(
            f"{self.base_url}/reset",
            json={"task": task.to_dict()},
            timeout=self.timeout,
        )
        response.raise_for_status()

        data = response.json()
        observation = Observation.from_dict(data["observation"])
        runtime_ctx = data["runtime_context"]

        logger.info(f"Reset environment for task {task.id}")
        return observation, runtime_ctx

    def step(self, action: str, task_id: str) -> StepResult:
        """Execute an action in the environment.

        Args:
            action: The action to execute
            task_id: The task ID for the active episode

        Returns:
            StepResult containing observation, reward, done flag, and metadata

        Raises:
            requests.RequestException: If the request fails
        """
        response = self.session.post(
            f"{self.base_url}/step",
            json={"action": action, "task_id": task_id},
            timeout=self.timeout,
        )
        response.raise_for_status()

        data = response.json()
        return StepResult.from_dict(data)

    def get_trajectory(self, task_id: str) -> Trajectory:
        """Get the trajectory for a task.

        Args:
            task_id: The task ID to get trajectory for

        Returns:
            Complete trajectory for the episode

        Raises:
            requests.RequestException: If the request fails
        """
        response = self.session.get(
            f"{self.base_url}/trajectory/{task_id}",
            timeout=self.timeout,
        )
        response.raise_for_status()

        data = response.json()
        return Trajectory.from_dict(data)

    def score_trajectory(self, trajectory: Trajectory) -> float:
        """Score a trajectory.

        Args:
            trajectory: The trajectory to score

        Returns:
            Score as a float

        Raises:
            requests.RequestException: If the request fails
        """
        response = self.session.post(
            f"{self.base_url}/trajectory/score",
            json={"trajectory": trajectory.to_dict()},
            timeout=self.timeout,
        )
        response.raise_for_status()

        data = response.json()
        return data["score"]

    def cleanup(self, task_id: str) -> None:
        """Cleanup resources for a specific task.

        Args:
            task_id: The task ID to cleanup

        Raises:
            requests.RequestException: If the request fails
        """
        response = self.session.post(
            f"{self.base_url}/cleanup/{task_id}",
            timeout=self.timeout,
        )
        response.raise_for_status()

        logger.info(f"Cleaned up resources for task {task_id}")

    def run_episode(
        self,
        task: Task,
        agent_fn: callable,
        max_steps: Optional[int] = None,
    ) -> Trajectory:
        """Run a complete episode with an agent function.

        This is a convenience method that handles the reset/step loop.

        Args:
            task: The task to run
            agent_fn: Function that takes (observation, step_num) and returns an action
            max_steps: Maximum number of steps (optional)

        Returns:
            Complete trajectory

        Example:
            ```python
            def my_agent(obs, step_num):
                # Simple agent that returns code based on prompt
                if step_num == 0:
                    return "print('hello world')"
                return "exit()"

            trajectory = client.run_episode(task, my_agent, max_steps=10)
            ```
        """
        observation, runtime_ctx = self.reset(task)

        step_num = 0
        done = False

        while not done:
            if max_steps and step_num >= max_steps:
                logger.info(f"Episode truncated at {max_steps} steps")
                break

            # Get action from agent
            action = agent_fn(observation, step_num)

            # Execute step
            result = self.step(action, task.id)

            observation = result.observation
            done = result.done or result.truncated
            step_num += 1

            logger.info(
                f"Step {step_num}: reward={result.reward}, done={result.done}, "
                f"truncated={result.truncated}"
            )

        # Get final trajectory
        trajectory = self.get_trajectory(task.id)
        return trajectory

    def close(self) -> None:
        """Close the client session."""
        self.session.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
