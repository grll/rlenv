"""DSL-created environment wrapper."""

from typing import Callable, Dict, Any, List, Optional
import random

from .types import (
    Task, RuntimeInfo, EnvState, Step, Trajectory,
    StepResult, ResetResult, DatasetLoader, HandlerFunc, ScoreFunc
)
from .runtime import RuntimeManager


class Env:
    """RL Environment created from DSL definition."""

    def __init__(
        self,
        name: str,
        max_turns: int,
        dataset_loader: DatasetLoader,
        reset_fn: Callable[[Task, RuntimeInfo], str],
        step_fn: HandlerFunc,
        score_fn: Optional[ScoreFunc] = None,
        runtime_config: Any = None,
        runtime_selector: Optional[Callable[[Task], Dict[str, Any]]] = None
    ):
        self.name = name
        self.max_turns = max_turns
        self.dataset_loader = dataset_loader
        self.reset_fn = reset_fn
        self.step_fn = step_fn
        self.score_fn = score_fn
        self.runtime_config = runtime_config
        self.runtime_selector = runtime_selector

        # State
        self.tasks: List[Task] = []
        self.current_task: Optional[Task] = None
        self.current_state: Optional[EnvState] = None
        self.runtime_manager = RuntimeManager()
        self.current_runtime: Optional[RuntimeInfo] = None

    def load_tasks(self) -> None:
        """Load tasks from dataset."""
        self.tasks = self.dataset_loader()

    def reset(self, task_id: Optional[str] = None) -> ResetResult:
        """Reset environment with a new task."""
        # Clean up previous runtime
        if self.current_runtime:
            self.runtime_manager.stop_runtime(self.current_runtime)
            self.current_runtime = None

        # Load tasks if not loaded
        if not self.tasks:
            self.load_tasks()

        # Select task
        if task_id:
            self.current_task = next((t for t in self.tasks if t.id == task_id), None)
            if not self.current_task:
                raise ValueError(f"Task not found: {task_id}")
        else:
            self.current_task = random.choice(self.tasks)

        # Determine runtime configuration
        if self.runtime_selector:
            selected_runtime_config = self.runtime_selector(self.current_task)
        else:
            selected_runtime_config = self.runtime_config.config

        # Start runtime
        self.current_runtime = self.runtime_manager.start_runtime(
            task=self.current_task,
            runtime_config=selected_runtime_config,
            runtime_type=self.runtime_config.type
        )

        # Create trajectory
        trajectory = Trajectory(task_id=self.current_task.id)

        # Create state
        self.current_state = EnvState(
            task=self.current_task,
            runtime=self.current_runtime,
            trajectory=trajectory,
            turn=0,
            done=False
        )

        # Generate initial observation
        observation = self.reset_fn(self.current_task, self.current_runtime)

        return ResetResult(
            observation=observation,
            task=self.current_task,
            info={'runtime': self.current_runtime}
        )

    def step(self, action: str) -> StepResult:
        """Execute an action in the environment."""
        if not self.current_state:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        if self.current_state.done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")

        # Execute step function
        result = self.step_fn(action, self.current_state)

        # Update state
        self.current_state.turn += 1

        # Check if max turns reached
        if self.current_state.turn >= self.max_turns:
            result.done = True

        # Record step in trajectory
        step = Step(
            turn=self.current_state.turn,
            action=action,
            observation=result.observation,
            reward=result.reward,
            done=result.done,
            info=result.info
        )
        self.current_state.trajectory.add_step(step)

        # Update done state
        self.current_state.done = result.done

        return result

    def get_trajectory(self) -> Optional[Trajectory]:
        """Get current trajectory."""
        if self.current_state:
            return self.current_state.trajectory
        return None

    def score_trajectory(self, trajectory: Optional[Trajectory] = None) -> float:
        """Score a trajectory."""
        if trajectory is None:
            trajectory = self.get_trajectory()

        if trajectory is None:
            return 0.0

        if self.score_fn:
            return self.score_fn(trajectory)
        else:
            # Default scoring: total reward
            return trajectory.total_reward

    def cleanup(self) -> None:
        """Clean up resources."""
        if self.current_runtime:
            self.runtime_manager.stop_runtime(self.current_runtime)
            self.current_runtime = None

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.cleanup()

    def get_info(self) -> Dict[str, Any]:
        """Get environment information."""
        return {
            'name': self.name,
            'max_turns': self.max_turns,
            'num_tasks': len(self.tasks),
            'current_task': self.current_task.id if self.current_task else None,
            'current_turn': self.current_state.turn if self.current_state else 0,
            'done': self.current_state.done if self.current_state else False
        }

    def run_interactive(self) -> None:
        """Run environment in interactive mode."""
        print(f"\n=== {self.name} ===\n")

        # Reset
        reset_result = self.reset()
        print(f"Task: {reset_result.task.id}")
        print(f"\n{reset_result.observation}\n")

        # Interaction loop
        while not self.current_state.done:
            # Get action from user
            action = input(f"Turn {self.current_state.turn + 1}/{self.max_turns} > ").strip()

            if action.lower() in ['quit', 'exit', 'q']:
                print("Exiting...")
                break

            # Execute step
            result = self.step(action)

            # Show observation
            print(f"\nObservation: {result.observation}")
            print(f"Reward: {result.reward}")

            if result.done:
                print(f"\nEpisode finished!")
                trajectory = self.get_trajectory()
                score = self.score_trajectory(trajectory)
                print(f"Total reward: {trajectory.total_reward}")
                print(f"Score: {score}")
                print(f"Success: {trajectory.success}")
                break

        print()

    def run_episode(self, agent: Callable[[str], str]) -> Trajectory:
        """Run a full episode with an agent."""
        # Reset
        reset_result = self.reset()
        observation = reset_result.observation

        # Interaction loop
        while not self.current_state.done:
            # Get action from agent
            action = agent(observation)

            # Execute step
            result = self.step(action)
            observation = result.observation

        # Return trajectory
        return self.get_trajectory()

    def collect_trajectories(
        self,
        agent: Callable[[str], str],
        num_episodes: int,
        task_ids: Optional[List[str]] = None
    ) -> List[Trajectory]:
        """Collect multiple trajectories."""
        trajectories = []

        for i in range(num_episodes):
            # Select task
            if task_ids and i < len(task_ids):
                task_id = task_ids[i]
            else:
                task_id = None

            # Run episode
            try:
                trajectory = self.run_episode(agent)
                trajectories.append(trajectory)
            except Exception as e:
                print(f"Error in episode {i}: {e}")

        return trajectories
