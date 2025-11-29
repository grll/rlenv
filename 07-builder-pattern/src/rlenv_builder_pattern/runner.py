"""Episode runner for executing RL episodes."""

import time
from typing import Callable, Optional, Iterator
import logging

from .types import Task, Trajectory, Turn, Observation
from .builder import Env
from .runtime import RuntimeManager


logger = logging.getLogger(__name__)


class EpisodeRunner:
    """Runs episodes in RL environments."""

    def __init__(self, env: Env, runtime_manager: Optional[RuntimeManager] = None):
        """Initialize episode runner.

        Args:
            env: Environment to run episodes in
            runtime_manager: Runtime manager (creates new if not provided)
        """
        self.env = env
        self.runtime_manager = runtime_manager or RuntimeManager()

    def run_episode(
        self,
        task: Task,
        agent_fn: Callable[[Observation], str],
        max_turns: Optional[int] = None
    ) -> Trajectory:
        """Run a single episode.

        Args:
            task: Task to execute
            agent_fn: Agent function that takes observation and returns action
            max_turns: Override max turns (uses env default if not provided)

        Returns:
            Trajectory of the episode
        """
        max_turns = max_turns or self.env.max_turns
        trajectory = Trajectory(task=task)

        runtime_context = None

        try:
            # Start runtime environment
            logger.info(f"Starting runtime for task {task.id}")
            runtime_config = self.env.get_runtime_config(task)
            runtime_context = self.runtime_manager.start(runtime_config)
            logger.info(f"Runtime started: {runtime_context.to_dict()}")

            # Reset environment
            logger.info(f"Resetting environment for task {task.id}")
            observation = self.env.reset(task, runtime_context)
            logger.info(f"Environment reset complete")

            # Run episode
            for turn_num in range(max_turns):
                logger.info(f"Turn {turn_num + 1}/{max_turns}")

                # Get action from agent
                try:
                    action = agent_fn(observation)
                    logger.info(f"Agent action: {action[:100]}...")
                except Exception as e:
                    logger.error(f"Agent error: {e}")
                    trajectory.error = f"Agent error: {str(e)}"
                    trajectory.success = False
                    break

                # Execute step
                try:
                    step_result = self.env.step(action)
                    logger.info(f"Step result - reward: {step_result.reward}, done: {step_result.done}")
                except Exception as e:
                    logger.error(f"Step error: {e}")
                    trajectory.error = f"Step error: {str(e)}"
                    trajectory.success = False
                    break

                # Record turn
                turn = Turn(
                    turn_number=turn_num + 1,
                    action=action,
                    observation=step_result.observation,
                    reward=step_result.reward,
                    done=step_result.done,
                    info=step_result.info
                )
                trajectory.add_turn(turn)

                # Update observation for next turn
                observation = step_result.observation

                # Check if episode is done
                if step_result.done:
                    logger.info(f"Episode done after {turn_num + 1} turns")
                    trajectory.success = step_result.reward > 0
                    break

            # Calculate final score
            trajectory.final_reward = self.env.score(trajectory)
            logger.info(f"Final score: {trajectory.final_reward}")

            # If not explicitly marked as done, check if we hit max turns
            if not trajectory.success and not trajectory.error:
                trajectory.metadata["hit_max_turns"] = True

        except Exception as e:
            logger.error(f"Episode error: {e}", exc_info=True)
            trajectory.error = str(e)
            trajectory.success = False

        finally:
            # Cleanup environment
            try:
                self.env.cleanup()
            except Exception as e:
                logger.warning(f"Cleanup error: {e}")

            # Stop runtime
            if runtime_context:
                try:
                    logger.info("Stopping runtime")
                    self.runtime_manager.stop(runtime_context)
                except Exception as e:
                    logger.warning(f"Runtime cleanup error: {e}")

        return trajectory

    def run_episodes(
        self,
        agent_fn: Callable[[Observation], str],
        num_episodes: Optional[int] = None,
        max_turns: Optional[int] = None
    ) -> Iterator[Trajectory]:
        """Run multiple episodes from the environment's dataset.

        Args:
            agent_fn: Agent function that takes observation and returns action
            num_episodes: Number of episodes to run (None = all tasks)
            max_turns: Override max turns per episode

        Yields:
            Trajectory for each episode
        """
        dataset = self.env.get_dataset()

        episode_count = 0
        for task in dataset:
            if num_episodes is not None and episode_count >= num_episodes:
                break

            logger.info(f"=== Episode {episode_count + 1} - Task {task.id} ===")
            trajectory = self.run_episode(task, agent_fn, max_turns)
            yield trajectory

            episode_count += 1

        logger.info(f"Completed {episode_count} episodes")

    def run_batch(
        self,
        tasks: list[Task],
        agent_fn: Callable[[Observation], str],
        max_turns: Optional[int] = None
    ) -> list[Trajectory]:
        """Run a batch of tasks.

        Args:
            tasks: List of tasks to run
            agent_fn: Agent function
            max_turns: Override max turns per episode

        Returns:
            List of trajectories
        """
        trajectories = []

        for idx, task in enumerate(tasks):
            logger.info(f"=== Batch {idx + 1}/{len(tasks)} - Task {task.id} ===")
            trajectory = self.run_episode(task, agent_fn, max_turns)
            trajectories.append(trajectory)

        return trajectories

    def cleanup(self) -> None:
        """Cleanup all runtime resources."""
        self.runtime_manager.cleanup_all()


class DummyAgent:
    """Dummy agent for testing."""

    def __init__(self, actions: list[str]):
        """Initialize with predefined actions.

        Args:
            actions: List of actions to take
        """
        self.actions = actions
        self.action_idx = 0

    def __call__(self, observation: Observation) -> str:
        """Get next action.

        Args:
            observation: Current observation (ignored)

        Returns:
            Next action from the list
        """
        if self.action_idx >= len(self.actions):
            return '{"type": "done"}'

        action = self.actions[self.action_idx]
        self.action_idx += 1
        return action


class SimpleAgent:
    """Simple rule-based agent."""

    def __init__(self, prompt_template: str = "Action: {observation}"):
        """Initialize agent.

        Args:
            prompt_template: Template for generating actions
        """
        self.prompt_template = prompt_template
        self.turn_count = 0

    def __call__(self, observation: Observation) -> str:
        """Generate action based on observation.

        Args:
            observation: Current observation

        Returns:
            Action to take
        """
        self.turn_count += 1

        # Simple action based on observation
        if "error" in observation.content.lower():
            return '{"type": "retry"}'
        elif "success" in observation.content.lower():
            return '{"type": "done"}'
        else:
            return f'{{"type": "action", "step": {self.turn_count}}}'
