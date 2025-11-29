"""
Episode runner for executing RL environment episodes.

Handles:
- Single episode execution
- Multi-turn agentic loops
- Trajectory collection
- Timeout handling
- Error recovery
"""

import time
import json
from pathlib import Path
from datetime import datetime
from typing import Optional, Callable, List
from concurrent.futures import ThreadPoolExecutor, as_completed

from .env import Env
from .runtime import RuntimeManager
from .types import (
    Task,
    Observation,
    Step,
    Trajectory,
    EpisodeConfig,
    BatchConfig,
    RuntimeContext
)


class EpisodeRunner:
    """
    Runs episodes in RL environments with multi-turn agentic loops.

    The runner:
    1. Sets up the runtime (Docker/Compose)
    2. Resets the environment with a task
    3. Executes the agentic loop (action -> step -> observe)
    4. Collects trajectory data
    5. Cleans up resources
    """

    def __init__(
        self,
        env: Env,
        runtime_manager: Optional[RuntimeManager] = None
    ):
        """
        Initialize EpisodeRunner.

        Args:
            env: Environment to run episodes in
            runtime_manager: RuntimeManager instance (creates new if None)
        """
        self.env = env
        self.runtime_manager = runtime_manager or RuntimeManager()

    def run_episode(
        self,
        task: Task,
        agent_fn: Callable[[Observation], str],
        config: Optional[EpisodeConfig] = None,
        save_trajectory: bool = True
    ) -> Trajectory:
        """
        Run a single episode with an agent.

        Args:
            task: Task to run
            agent_fn: Function that takes observation and returns action
            config: Episode configuration
            save_trajectory: Save trajectory to disk

        Returns:
            Trajectory of the episode

        Raises:
            RuntimeError: If episode fails critically
        """
        config = config or self.env.get_episode_config()

        trajectory = Trajectory(task=task)
        runtime_context = None

        try:
            # Start runtime if needed
            if self.env.runtime_fn:
                runtime_config = self.env.runtime_fn(task)
                runtime_context = self.runtime_manager.start(
                    task=task,
                    config=runtime_config,
                    wait_for_ready=True,
                    max_wait=60
                )

                # Call on_ready hook
                if self.env.on_ready:
                    self.env.on_ready(task, runtime_context)

            # Reset environment
            if self.env.reset_fn and runtime_context:
                observation = self.env.reset_fn(task, runtime_context)
            else:
                observation = Observation(content=task.prompt)

            # Run episode loop
            episode_start = time.time()

            for turn in range(config.max_turns):
                # Check episode timeout
                if time.time() - episode_start > config.episode_timeout:
                    trajectory.metadata["timeout"] = "episode"
                    break

                # Get action from agent
                try:
                    step_start = time.time()
                    action = agent_fn(observation)
                    agent_time = time.time() - step_start
                except Exception as e:
                    if config.raise_on_error:
                        raise
                    trajectory.metadata["agent_error"] = str(e)
                    break

                # Execute step
                try:
                    step_start = time.time()
                    if self.env.step_fn and runtime_context:
                        result = self.env.step_fn(action, runtime_context)
                    else:
                        # No step function, just echo
                        result = self._default_step(action)

                    step_time = time.time() - step_start

                    # Check step timeout
                    if step_time > config.timeout:
                        trajectory.metadata["timeout"] = "step"
                        break

                except Exception as e:
                    if config.raise_on_error:
                        raise
                    # Create error step
                    result = self._error_step(str(e))
                    trajectory.metadata["step_error"] = str(e)

                # Record step
                step = Step(
                    action=action,
                    observation=result.observation,
                    reward=result.reward,
                    done=result.done,
                    info={
                        **result.info,
                        "turn": turn,
                        "agent_time": agent_time,
                        "step_time": step_time
                    }
                )
                trajectory.add_step(step)

                # Update observation for next turn
                observation = result.observation

                # Check if done
                if result.done:
                    trajectory.success = result.reward > 0
                    break

            # Call on_end hook
            if self.env.on_end and runtime_context:
                try:
                    self.env.on_end(trajectory, runtime_context)
                except Exception as e:
                    trajectory.metadata["on_end_error"] = str(e)

            # Score trajectory
            if self.env.score_fn:
                trajectory.metadata["score"] = self.env.score_fn(trajectory)

            # Save trajectory
            if save_trajectory and config.save_trajectory:
                self._save_trajectory(trajectory, config.trajectory_dir)

            return trajectory

        except Exception as e:
            trajectory.metadata["fatal_error"] = str(e)
            if config.raise_on_error:
                raise
            return trajectory

        finally:
            # Cleanup runtime
            if runtime_context:
                try:
                    self.runtime_manager.stop(runtime_context.runtime_id)
                except Exception as e:
                    print(f"Warning: Error during cleanup: {e}")

    def _default_step(self, action: str):
        """Default step function when none is provided."""
        from .types import StepResult
        return StepResult(
            observation=Observation(content=f"Action: {action}"),
            reward=0.0,
            done=True,
            info={"default_step": True}
        )

    def _error_step(self, error_msg: str):
        """Create an error step result."""
        from .types import StepResult
        return StepResult(
            observation=Observation(content=f"Error: {error_msg}"),
            reward=0.0,
            done=True,
            info={"error": error_msg}
        )

    def _save_trajectory(self, trajectory: Trajectory, directory: str) -> None:
        """Save trajectory to JSON file."""
        output_dir = Path(directory)
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{trajectory.task.id}_{timestamp}.json"
        filepath = output_dir / filename

        with open(filepath, 'w') as f:
            json.dump(trajectory.to_dict(), f, indent=2)

    def run_batch(
        self,
        agent_fn: Callable[[Observation], str],
        episode_config: Optional[EpisodeConfig] = None,
        batch_config: Optional[BatchConfig] = None
    ) -> List[Trajectory]:
        """
        Run multiple episodes in batch.

        Args:
            agent_fn: Agent function
            episode_config: Episode configuration
            batch_config: Batch configuration

        Returns:
            List of trajectories
        """
        episode_config = episode_config or self.env.get_episode_config()
        batch_config = batch_config or BatchConfig()

        if not self.env.dataset_fn:
            raise ValueError("Environment must have dataset_fn for batch runs")

        # Load tasks
        tasks = list(self.env.dataset_fn())
        if batch_config.shuffle:
            import random
            random.shuffle(tasks)

        # Limit to num_episodes
        tasks = tasks[:batch_config.num_episodes]

        trajectories = []

        if batch_config.parallel > 1:
            # Parallel execution
            with ThreadPoolExecutor(max_workers=batch_config.parallel) as executor:
                futures = {
                    executor.submit(
                        self.run_episode,
                        task,
                        agent_fn,
                        episode_config
                    ): task
                    for task in tasks
                }

                for i, future in enumerate(as_completed(futures), 1):
                    try:
                        trajectory = future.result()
                        trajectories.append(trajectory)

                        if i % batch_config.save_every == 0:
                            self._save_batch_results(
                                trajectories,
                                batch_config.output_dir,
                                i
                            )

                    except Exception as e:
                        print(f"Error in episode: {e}")

        else:
            # Sequential execution
            for i, task in enumerate(tasks, 1):
                try:
                    trajectory = self.run_episode(task, agent_fn, episode_config)
                    trajectories.append(trajectory)

                    if i % batch_config.save_every == 0:
                        self._save_batch_results(
                            trajectories,
                            batch_config.output_dir,
                            i
                        )

                except Exception as e:
                    print(f"Error in episode {task.id}: {e}")

        # Final save
        self._save_batch_results(
            trajectories,
            batch_config.output_dir,
            len(trajectories)
        )

        return trajectories

    def _save_batch_results(
        self,
        trajectories: List[Trajectory],
        output_dir: str,
        checkpoint: int
    ) -> None:
        """Save batch results to JSON."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save summary
        summary = {
            "env_name": self.env.name,
            "checkpoint": checkpoint,
            "num_episodes": len(trajectories),
            "success_rate": sum(t.success for t in trajectories) / len(trajectories) if trajectories else 0,
            "avg_reward": sum(t.total_reward for t in trajectories) / len(trajectories) if trajectories else 0,
            "avg_steps": sum(len(t.steps) for t in trajectories) / len(trajectories) if trajectories else 0,
            "timestamp": datetime.now().isoformat()
        }

        summary_path = output_path / f"summary_{checkpoint}.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        # Save full trajectories
        trajectories_path = output_path / f"trajectories_{checkpoint}.jsonl"
        with open(trajectories_path, 'w') as f:
            for traj in trajectories:
                f.write(json.dumps(traj.to_dict()) + '\n')

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        # RuntimeManager handles its own cleanup
        pass


def simple_agent(observation: Observation) -> str:
    """
    Simple echo agent for testing.

    Args:
        observation: Current observation

    Returns:
        Action (echoes observation)
    """
    return f"Received: {observation.content}"


def random_agent(observation: Observation, actions: List[str]) -> str:
    """
    Random agent that selects from a list of actions.

    Args:
        observation: Current observation
        actions: List of possible actions

    Returns:
        Random action
    """
    import random
    return random.choice(actions)
