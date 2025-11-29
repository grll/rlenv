"""Episode runner for executing RL environment episodes.

This module provides the EpisodeRunner which can work with any object
implementing the Environment protocol.
"""

import logging
from typing import Callable, Any
from collections.abc import Iterator

from .types import Task, Action, Trajectory, Observation
from .protocols import Environment
from .runtime import RuntimeManager
from .validators import validate_environment

logger = logging.getLogger(__name__)


class EpisodeRunner:
    """Runs episodes in RL environments using the Protocol-based approach.

    This runner works with ANY object implementing the Environment protocol,
    without requiring inheritance from a base class.
    """

    def __init__(
        self,
        env: Environment,
        runtime_manager: RuntimeManager | None = None,
        validate: bool = True,
    ):
        """Initialize the episode runner.

        Args:
            env: Environment implementing the Environment protocol
            runtime_manager: RuntimeManager instance (creates new if None)
            validate: Whether to validate protocol compliance on init

        Raises:
            ProtocolValidationError: If env doesn't implement Environment protocol
        """
        if validate:
            validate_environment(env)

        self.env = env
        self.runtime_manager = runtime_manager or RuntimeManager()

    def run_episode(
        self,
        task: Task,
        agent_fn: Callable[[Observation, int], str],
        max_turns: int | None = None,
    ) -> Trajectory:
        """Run a single episode with the given task.

        Args:
            task: Task to execute
            agent_fn: Agent function that takes (observation, turn) and returns action
            max_turns: Maximum turns (uses env.max_turns if None)

        Returns:
            Trajectory of the episode
        """
        max_turns = max_turns or self.env.max_turns
        trajectory = Trajectory(task=task)

        # Get runtime configuration and create runtime
        runtime_config = self.env.get_runtime(task)
        runtime = self.runtime_manager.create_runtime(runtime_config, task.id)

        try:
            # Reset environment
            observation = self.env.reset(task, runtime)
            logger.info(f"Episode started for task {task.id}")

            turn = 0
            while turn < max_turns:
                # Check if done
                if observation.done:
                    logger.info(f"Episode completed early at turn {turn}")
                    break

                # Get action from agent
                action_str = agent_fn(observation, turn)
                action = Action(content=action_str, metadata={"turn": turn})

                # Take step
                step_result = self.env.step(action_str, runtime)

                # Record step
                trajectory.steps.append((action, step_result.observation))

                # Update observation
                observation = step_result.observation

                # Check if episode is done or truncated
                if step_result.done or step_result.truncated:
                    logger.info(
                        f"Episode ended at turn {turn + 1} "
                        f"(done={step_result.done}, truncated={step_result.truncated})"
                    )
                    break

                turn += 1

            # Score the trajectory
            trajectory.final_reward = self.env.score(trajectory)
            trajectory.metadata["turns"] = turn + 1
            trajectory.metadata["completed"] = observation.done

            logger.info(
                f"Episode finished: {task.id}, "
                f"turns={trajectory.metadata['turns']}, "
                f"reward={trajectory.final_reward}"
            )

            return trajectory

        finally:
            # Clean up runtime
            self.runtime_manager.cleanup_runtime(runtime)

    def run_episodes(
        self,
        agent_fn: Callable[[Observation, int], str],
        num_episodes: int | None = None,
        max_turns: int | None = None,
    ) -> Iterator[Trajectory]:
        """Run multiple episodes from the environment's dataset.

        Args:
            agent_fn: Agent function that takes (observation, turn) and returns action
            num_episodes: Number of episodes to run (None = all tasks in dataset)
            max_turns: Maximum turns per episode (uses env.max_turns if None)

        Yields:
            Trajectory for each completed episode
        """
        dataset = self.env.get_dataset()

        episodes_run = 0
        for task in dataset:
            if num_episodes is not None and episodes_run >= num_episodes:
                break

            try:
                trajectory = self.run_episode(task, agent_fn, max_turns)
                yield trajectory
                episodes_run += 1
            except Exception as e:
                logger.error(f"Error running episode for task {task.id}: {e}")
                # Continue with next task
                continue

    def collect_trajectories(
        self,
        agent_fn: Callable[[Observation, int], str],
        num_episodes: int | None = None,
        max_turns: int | None = None,
    ) -> list[Trajectory]:
        """Collect trajectories from multiple episodes.

        Args:
            agent_fn: Agent function that takes (observation, turn) and returns action
            num_episodes: Number of episodes to run (None = all tasks)
            max_turns: Maximum turns per episode (uses env.max_turns if None)

        Returns:
            List of trajectories
        """
        trajectories = []
        for trajectory in self.run_episodes(agent_fn, num_episodes, max_turns):
            trajectories.append(trajectory)

        logger.info(f"Collected {len(trajectories)} trajectories")
        return trajectories


class BatchRunner:
    """Runs multiple environments in batch for data collection.

    Useful for collecting diverse trajectories across different environments.
    """

    def __init__(
        self,
        envs: list[Environment],
        runtime_manager: RuntimeManager | None = None,
        validate: bool = True,
    ):
        """Initialize batch runner.

        Args:
            envs: List of environments implementing Environment protocol
            runtime_manager: Shared RuntimeManager (creates new if None)
            validate: Whether to validate protocol compliance
        """
        self.runners = [
            EpisodeRunner(env, runtime_manager, validate) for env in envs
        ]
        self.runtime_manager = runtime_manager or RuntimeManager()

    def collect_trajectories(
        self,
        agent_fn: Callable[[Observation, int], str],
        episodes_per_env: int = 1,
        max_turns: int | None = None,
    ) -> dict[str, list[Trajectory]]:
        """Collect trajectories from all environments.

        Args:
            agent_fn: Agent function
            episodes_per_env: Number of episodes per environment
            max_turns: Maximum turns per episode

        Returns:
            Dictionary mapping environment name to trajectories
        """
        results = {}

        for runner in self.runners:
            env_name = runner.env.name
            logger.info(f"Collecting trajectories from {env_name}")

            trajectories = runner.collect_trajectories(
                agent_fn, num_episodes=episodes_per_env, max_turns=max_turns
            )
            results[env_name] = trajectories

        return results

    def cleanup(self) -> None:
        """Clean up all runtimes."""
        self.runtime_manager.cleanup_all()


def simple_agent(observation: Observation, turn: int) -> str:
    """A simple example agent for testing.

    Args:
        observation: Current observation
        turn: Current turn number

    Returns:
        Action string
    """
    # Simple agent that just echoes turn number
    return f"echo 'Turn {turn}: {observation.output[:50]}'"


def interactive_agent(observation: Observation, turn: int) -> str:
    """An interactive agent that prompts for user input.

    Args:
        observation: Current observation
        turn: Current turn number

    Returns:
        Action string from user input
    """
    print(f"\n=== Turn {turn} ===")
    print(f"Observation: {observation.output}")
    if observation.metadata:
        print(f"Metadata: {observation.metadata}")

    action = input("\nEnter action: ")
    return action
