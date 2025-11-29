"""Plugin-based RL environment."""

import logging
from typing import Optional, Iterator
from .types import Task, Observation, StepResult, Trajectory, RuntimeConfig, RuntimeContext
from .plugin import (
    Plugin,
    RuntimePlugin,
    DatasetPlugin,
    StepPlugin,
    ScoringPlugin,
    MiddlewarePlugin
)
from .runtime import RuntimeManager

logger = logging.getLogger(__name__)


class Env:
    """Plugin-based RL environment for LLM training.

    This environment uses a plugin architecture to provide flexible,
    composable functionality for RL training loops.

    Example:
        env = (
            Env("code_execution")
            .use(DockerPlugin("python:3.11"))
            .use(JSONLDatasetPlugin("tasks.jsonl"))
            .use(BashStepPlugin())
            .use(FinalRewardScoringPlugin())
        )

        for trajectory in env.collect_trajectories(num_episodes=100):
            # Process trajectory for training
            pass
    """

    def __init__(self, name: str, max_turns: int = 10):
        """Initialize the environment.

        Args:
            name: Name of the environment
            max_turns: Maximum number of turns per episode
        """
        self.name = name
        self.max_turns = max_turns

        # Plugin storage
        self._runtime_plugin: Optional[RuntimePlugin] = None
        self._dataset_plugin: Optional[DatasetPlugin] = None
        self._step_plugin: Optional[StepPlugin] = None
        self._scoring_plugin: Optional[ScoringPlugin] = None
        self._middleware: list[MiddlewarePlugin] = []

        # State
        self._current_task: Optional[Task] = None
        self._current_runtime: Optional[RuntimeContext] = None
        self._current_turn: int = 0
        self._current_trajectory: Optional[Trajectory] = None

    def use(self, plugin: Plugin) -> "Env":
        """Attach a plugin to the environment.

        Args:
            plugin: Plugin instance to attach

        Returns:
            Self for method chaining

        Raises:
            ValueError: If plugin type is already registered
        """
        # Setup the plugin
        plugin.setup(self)

        # Store plugin based on type
        if isinstance(plugin, RuntimePlugin):
            if self._runtime_plugin is not None:
                logger.warning(f"Replacing existing runtime plugin")
            self._runtime_plugin = plugin

        elif isinstance(plugin, DatasetPlugin):
            if self._dataset_plugin is not None:
                logger.warning(f"Replacing existing dataset plugin")
            self._dataset_plugin = plugin

        elif isinstance(plugin, StepPlugin):
            if self._step_plugin is not None:
                logger.warning(f"Replacing existing step plugin")
            self._step_plugin = plugin

        elif isinstance(plugin, ScoringPlugin):
            if self._scoring_plugin is not None:
                logger.warning(f"Replacing existing scoring plugin")
            self._scoring_plugin = plugin

        elif isinstance(plugin, MiddlewarePlugin):
            self._middleware.append(plugin)

        else:
            logger.warning(f"Unknown plugin type: {type(plugin)}")

        return self

    def _validate_plugins(self) -> None:
        """Validate that required plugins are configured.

        Raises:
            RuntimeError: If required plugins are missing
        """
        if self._runtime_plugin is None:
            raise RuntimeError("RuntimePlugin is required but not configured")
        if self._dataset_plugin is None:
            raise RuntimeError("DatasetPlugin is required but not configured")
        if self._step_plugin is None:
            raise RuntimeError("StepPlugin is required but not configured")

    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Get runtime configuration for a task.

        Args:
            task: Task to get runtime for

        Returns:
            RuntimeConfig
        """
        if self._runtime_plugin is None:
            raise RuntimeError("No runtime plugin configured")
        return self._runtime_plugin.get_runtime(task)

    def reset(self, task: Optional[Task] = None) -> Observation:
        """Reset the environment for a new episode.

        Args:
            task: Task to reset for (if None, gets next from dataset)

        Returns:
            Initial observation

        Raises:
            RuntimeError: If required plugins not configured
        """
        self._validate_plugins()

        # Get task if not provided
        if task is None:
            if self._dataset_plugin is None:
                raise RuntimeError("No task provided and no dataset plugin configured")
            try:
                task = next(self._dataset_plugin.get_dataset())
            except StopIteration:
                raise RuntimeError("No more tasks in dataset")

        self._current_task = task
        self._current_turn = 0
        self._current_trajectory = Trajectory(task=task)

        # Get runtime config and create runtime context
        runtime_config = self.get_runtime(task)
        self._current_runtime = RuntimeManager.create_runtime(runtime_config)

        # Apply before_reset middleware
        for mw in self._middleware:
            mw.before_reset(task, self._current_runtime)

        # Start the runtime
        try:
            self._current_runtime.start()
        except Exception as e:
            logger.error(f"Failed to start runtime: {e}")
            raise

        # Create initial observation
        observation = Observation(
            text=task.prompt,
            turn=0,
            metadata={"task_id": task.id}
        )

        # Apply after_reset middleware
        for mw in self._middleware:
            observation = mw.after_reset(task, self._current_runtime, observation)

        logger.info(f"Reset environment for task: {task.id}")
        return observation

    def step(self, action: str) -> StepResult:
        """Execute a step in the environment.

        Args:
            action: Action to execute

        Returns:
            StepResult

        Raises:
            RuntimeError: If environment not reset
        """
        if self._current_runtime is None or self._current_task is None:
            raise RuntimeError("Environment not reset. Call reset() first.")

        if self._step_plugin is None:
            raise RuntimeError("No step plugin configured")

        # Increment turn
        self._current_turn += 1

        # Apply before_step middleware
        modified_action = action
        for mw in self._middleware:
            modified_action = mw.before_step(modified_action, self._current_runtime)

        # Execute step
        try:
            result = self._step_plugin.step(modified_action, self._current_runtime)
            result.observation.turn = self._current_turn

            # Check if max turns reached
            if self._current_turn >= self.max_turns and not result.done:
                result.done = True
                result.observation.metadata["truncated"] = True
                logger.info(f"Episode truncated at {self._current_turn} turns")

        except Exception as e:
            logger.error(f"Error executing step: {e}")
            result = StepResult(
                observation=Observation(
                    text=f"Error: {str(e)}",
                    error=str(e),
                    turn=self._current_turn
                ),
                reward=0.0,
                done=True,
                info={"error": str(e)}
            )

        # Apply after_step middleware
        for mw in reversed(self._middleware):
            result = mw.after_step(action, self._current_runtime, result)

        # Add to trajectory
        if self._current_trajectory:
            self._current_trajectory.add_step(action, result)

        logger.debug(f"Step {self._current_turn}: action={action[:50]}..., reward={result.reward}, done={result.done}")

        return result

    def close(self) -> None:
        """Close the environment and cleanup resources."""
        if self._current_runtime:
            try:
                self._current_runtime.stop()
            except Exception as e:
                logger.error(f"Error stopping runtime: {e}")
            finally:
                self._current_runtime = None

        self._current_task = None
        self._current_turn = 0
        self._current_trajectory = None

    def rollout(self, task: Optional[Task] = None, agent_fn=None) -> Trajectory:
        """Execute a complete episode.

        Args:
            task: Task to rollout (if None, gets next from dataset)
            agent_fn: Function that takes observation and returns action.
                     If None, returns empty string.

        Returns:
            Trajectory of the episode
        """
        if agent_fn is None:
            agent_fn = lambda obs: ""

        # Reset environment
        obs = self.reset(task)

        # Execute episode
        done = False
        while not done:
            # Get action from agent
            action = agent_fn(obs)

            # Execute step
            result = self.step(action)
            obs = result.observation
            done = result.done

        # Close runtime
        self.close()

        # Score trajectory if scoring plugin available
        if self._scoring_plugin and self._current_trajectory:
            score = self._scoring_plugin.score(self._current_trajectory)
            self._current_trajectory.metadata["score"] = score

        return self._current_trajectory

    def collect_trajectories(
        self,
        num_episodes: Optional[int] = None,
        agent_fn=None,
        tasks: Optional[list[Task]] = None
    ) -> Iterator[Trajectory]:
        """Collect multiple trajectories.

        Args:
            num_episodes: Number of episodes to collect (if None, use all tasks in dataset)
            agent_fn: Function that takes observation and returns action
            tasks: List of specific tasks to use (if None, use dataset)

        Yields:
            Trajectory objects
        """
        if tasks is None:
            # Use dataset
            if self._dataset_plugin is None:
                raise RuntimeError("No dataset plugin configured and no tasks provided")

            dataset = self._dataset_plugin.get_dataset()
            if num_episodes is not None:
                # Limit to num_episodes
                task_iter = (next(dataset) for _ in range(num_episodes))
            else:
                task_iter = dataset
        else:
            # Use provided tasks
            task_iter = iter(tasks[:num_episodes] if num_episodes else tasks)

        # Collect trajectories
        episode_count = 0
        for task in task_iter:
            try:
                logger.info(f"Collecting trajectory {episode_count + 1} for task: {task.id}")
                trajectory = self.rollout(task, agent_fn)
                yield trajectory
                episode_count += 1
            except Exception as e:
                logger.error(f"Error collecting trajectory for task {task.id}: {e}")
                # Continue to next task
                continue

        logger.info(f"Collected {episode_count} trajectories")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()

    def __str__(self) -> str:
        return f"Env(name={self.name}, max_turns={self.max_turns})"

    def __repr__(self) -> str:
        return self.__str__()
