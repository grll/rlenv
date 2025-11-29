"""Base environment class for RL environments."""

from abc import ABC, abstractmethod
from typing import Iterator

from .types import (
    RuntimeConfig,
    RuntimeContext,
    Task,
    Observation,
    StepResult,
    Trajectory,
)


class BaseEnv(ABC):
    """Abstract base class for RL environments.

    This class provides the core interface that all RL environments must implement.
    It supports dynamic per-task runtime configuration, multi-turn agentic loops,
    and trajectory collection for training.

    Example:
        ```python
        class MyEnv(BaseEnv):
            def get_runtime(self, task):
                return DockerRuntimeConfig(image="python:3.11")

            def get_dataset(self):
                yield Task(id="1", prompt="Write hello world")

            def reset(self, task, runtime):
                return Observation(content=task.prompt)

            def step(self, action, runtime):
                # Execute action in runtime
                result = self._execute(action, runtime)
                return StepResult(
                    observation=Observation(content=result),
                    done=True,
                    reward=1.0
                )

            def score(self, trajectory):
                return trajectory.total_reward()
        ```
    """

    @abstractmethod
    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Get the runtime configuration for a specific task.

        This method allows dynamic runtime selection based on task properties.
        For example, you might choose different Docker images based on the
        programming language specified in the task metadata.

        Args:
            task: The task to get runtime configuration for

        Returns:
            RuntimeConfig object specifying how to run the environment

        Example:
            ```python
            def get_runtime(self, task):
                lang = task.metadata.get("language", "python")
                if lang == "python":
                    return DockerRuntimeConfig(image="python:3.11")
                elif lang == "javascript":
                    return DockerRuntimeConfig(image="node:20")
                else:
                    return LocalRuntimeConfig(command=["bash"])
            ```
        """
        pass

    @abstractmethod
    def get_dataset(self) -> Iterator[Task]:
        """Get the dataset of tasks for this environment.

        This method should yield Task objects representing individual episodes.
        It can load from files, databases, or generate tasks dynamically.

        Yields:
            Task objects to be solved

        Example:
            ```python
            def get_dataset(self):
                for i in range(100):
                    yield Task(
                        id=f"task_{i}",
                        prompt=f"Solve problem {i}",
                        metadata={"difficulty": "easy"}
                    )
            ```
        """
        pass

    @abstractmethod
    def reset(self, task: Task, runtime_ctx: RuntimeContext) -> Observation:
        """Reset the environment for a new task episode.

        This is called at the start of each episode to initialize the environment
        with a specific task. The runtime is already started and ready to use.

        Args:
            task: The task to initialize the episode with
            runtime_ctx: Context about the running environment (URLs, ports, etc.)

        Returns:
            Initial observation for the agent

        Example:
            ```python
            def reset(self, task, runtime_ctx):
                # Send initial setup to the runtime
                response = requests.post(
                    f"{runtime_ctx.main_url}/setup",
                    json={"task": task.prompt}
                )
                return Observation(content=task.prompt)
            ```
        """
        pass

    @abstractmethod
    def step(self, action: str, runtime_ctx: RuntimeContext) -> StepResult:
        """Execute an action in the environment.

        This is called for each agent action during an episode. It should execute
        the action in the runtime and return the results.

        Args:
            action: The action to execute (typically a string from the agent)
            runtime_ctx: Context about the running environment

        Returns:
            StepResult containing observation, reward, done flag, and metadata

        Example:
            ```python
            def step(self, action, runtime_ctx):
                # Execute code in the runtime
                response = requests.post(
                    f"{runtime_ctx.main_url}/execute",
                    json={"code": action}
                )
                result = response.json()

                return StepResult(
                    observation=Observation(content=result["output"]),
                    done=result.get("tests_passed", False),
                    reward=1.0 if result.get("tests_passed") else 0.0,
                    info={"execution_time": result.get("time")}
                )
            ```
        """
        pass

    @abstractmethod
    def score(self, trajectory: Trajectory) -> float:
        """Score a completed trajectory.

        This method is used to evaluate the quality of a trajectory for training.
        It can use any criteria: task completion, efficiency, code quality, etc.

        Args:
            trajectory: The completed trajectory to score

        Returns:
            Score as a float (typically 0.0 to 1.0, but any range is allowed)

        Example:
            ```python
            def score(self, trajectory):
                # Score based on success and efficiency
                if not trajectory.steps:
                    return 0.0

                success = trajectory.steps[-1].done
                num_steps = len(trajectory.steps)

                if success:
                    # Reward fewer steps
                    return 1.0 - (min(num_steps, 10) / 20)
                else:
                    return 0.0
            ```
        """
        pass

    def on_runtime_ready(self, task: Task, runtime_ctx: RuntimeContext) -> None:
        """Lifecycle hook called when runtime is ready but before reset.

        This is useful for one-time setup operations that should happen after
        the runtime starts but before the episode begins.

        Args:
            task: The task that will be run
            runtime_ctx: Context about the running environment

        Example:
            ```python
            def on_runtime_ready(self, task, runtime_ctx):
                # Install dependencies
                requests.post(
                    f"{runtime_ctx.main_url}/install",
                    json={"packages": task.metadata.get("dependencies", [])}
                )
            ```
        """
        pass

    def on_episode_end(
        self, task: Task, trajectory: Trajectory, runtime_ctx: RuntimeContext
    ) -> None:
        """Lifecycle hook called after an episode completes.

        This is useful for cleanup, logging, or extracting additional metrics
        from the runtime before it's torn down.

        Args:
            task: The task that was run
            trajectory: The completed trajectory
            runtime_ctx: Context about the running environment

        Example:
            ```python
            def on_episode_end(self, task, trajectory, runtime_ctx):
                # Extract logs for debugging
                response = requests.get(f"{runtime_ctx.main_url}/logs")
                trajectory.metadata["logs"] = response.text
            ```
        """
        pass

    def get_max_steps(self) -> int:
        """Get maximum number of steps per episode.

        Returns:
            Maximum number of steps (default: 100)
        """
        return 100

    def should_truncate(self, num_steps: int) -> bool:
        """Check if episode should be truncated due to step limit.

        Args:
            num_steps: Current number of steps in the episode

        Returns:
            True if episode should be truncated
        """
        return num_steps >= self.get_max_steps()
