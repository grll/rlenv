"""Pure functional episode runner for RL environments.

Provides generator-based episode execution with immutable trajectories.
"""

from typing import Generator, Callable, Iterator
from .types import (
    Task,
    Observation,
    Step,
    Trajectory,
    EnvState,
    RuntimeContext,
    StepResult,
)
from .env import Env
from .runtime import create_runtime, CleanupFn


# Type alias for agent policy function
PolicyFn = Callable[[Observation, EnvState], str]


def run_episode(
    env: Env,
    task: Task,
    policy_fn: PolicyFn,
    runtime_ctx: RuntimeContext | None = None
) -> Trajectory:
    """Run a complete episode with a policy function.

    Args:
        env: Environment
        task: Task to execute
        policy_fn: Function that takes (Observation, EnvState) and returns action string
        runtime_ctx: Optional existing runtime context (if None, creates new one)

    Returns:
        Completed Trajectory

    Example:
        >>> def simple_policy(obs, state):
        ...     return "print('hello')"
        >>> trajectory = run_episode(env, task, simple_policy)
    """
    # Create runtime if not provided
    if runtime_ctx is None:
        runtime_config = env.runtime_fn(task)
        runtime_ctx, cleanup = create_runtime(runtime_config)
    else:
        cleanup = lambda: None

    try:
        # Initialize state
        state = EnvState()
        steps = []

        # Reset environment
        obs = env.reset_fn(task, runtime_ctx)

        # Run episode loop
        while state.turn < env.max_turns:
            # Get action from policy
            action = policy_fn(obs, state)

            # Take step
            result, state = env.step_fn(action, runtime_ctx, state)

            # Record step
            step = Step(
                action=action,
                observation=result.observation.content,
                reward=result.reward,
                info=result.info
            )
            steps.append(step)

            # Update observation
            obs = result.observation

            # Check if done
            if result.done:
                break

        # Create trajectory
        trajectory = Trajectory(
            task=task,
            steps=tuple(steps),
            final_score=0.0
        )

        # Score trajectory
        final_score = env.score_fn(trajectory)
        trajectory = Trajectory(
            task=task,
            steps=tuple(steps),
            final_score=final_score,
            metadata={"max_turns": env.max_turns, "env_name": env.name}
        )

        return trajectory

    finally:
        cleanup()


def run_episode_interactive(
    env: Env,
    task: Task,
    runtime_ctx: RuntimeContext | None = None
) -> Generator[Observation, str, Trajectory]:
    """Run an episode as a generator for interactive control.

    Yields observations and expects actions to be sent back.

    Args:
        env: Environment
        task: Task to execute
        runtime_ctx: Optional existing runtime context

    Yields:
        Observation objects

    Returns:
        Final Trajectory when episode completes

    Example:
        >>> gen = run_episode_interactive(env, task)
        >>> obs = next(gen)  # Get initial observation
        >>> obs = gen.send("action1")  # Send action, get next obs
        >>> obs = gen.send("action2")
        >>> trajectory = gen.send("final_action")  # Returns trajectory when done
    """
    # Create runtime if not provided
    if runtime_ctx is None:
        runtime_config = env.runtime_fn(task)
        runtime_ctx, cleanup = create_runtime(runtime_config)
    else:
        cleanup = lambda: None

    try:
        # Initialize state
        state = EnvState()
        steps = []

        # Reset environment
        obs = env.reset_fn(task, runtime_ctx)

        # Run episode loop
        while state.turn < env.max_turns:
            # Yield observation and receive action
            action = yield obs

            if action is None:
                break

            # Take step
            result, state = env.step_fn(action, runtime_ctx, state)

            # Record step
            step = Step(
                action=action,
                observation=result.observation.content,
                reward=result.reward,
                info=result.info
            )
            steps.append(step)

            # Update observation
            obs = result.observation

            # Check if done
            if result.done:
                break

        # Create and score trajectory
        trajectory = Trajectory(
            task=task,
            steps=tuple(steps),
            final_score=0.0
        )
        final_score = env.score_fn(trajectory)
        trajectory = Trajectory(
            task=task,
            steps=tuple(steps),
            final_score=final_score,
            metadata={"max_turns": env.max_turns, "env_name": env.name}
        )

        return trajectory

    finally:
        cleanup()


def collect_trajectories(
    env: Env,
    policy_fn: PolicyFn,
    num_episodes: int,
    max_concurrent: int = 1
) -> list[Trajectory]:
    """Collect multiple trajectories from the environment.

    Args:
        env: Environment
        policy_fn: Policy function
        num_episodes: Number of episodes to collect
        max_concurrent: Maximum concurrent episodes (future: for parallel execution)

    Returns:
        List of Trajectories

    Example:
        >>> trajectories = collect_trajectories(env, policy, num_episodes=100)
        >>> avg_score = sum(t.final_score for t in trajectories) / len(trajectories)
    """
    trajectories = []
    dataset = env.dataset_fn()

    for i in range(num_episodes):
        try:
            task = next(dataset)
        except StopIteration:
            # Dataset exhausted, restart
            dataset = env.dataset_fn()
            task = next(dataset)

        trajectory = run_episode(env, task, policy_fn)
        trajectories.append(trajectory)

    return trajectories


def evaluate_policy(
    env: Env,
    policy_fn: PolicyFn,
    num_episodes: int = 10
) -> dict[str, float]:
    """Evaluate a policy on the environment.

    Args:
        env: Environment
        policy_fn: Policy function to evaluate
        num_episodes: Number of episodes to run

    Returns:
        Dict with evaluation metrics

    Example:
        >>> metrics = evaluate_policy(env, my_policy, num_episodes=50)
        >>> print(f"Average score: {metrics['mean_score']}")
    """
    trajectories = collect_trajectories(env, policy_fn, num_episodes)

    scores = [t.final_score for t in trajectories]
    rewards = [t.total_reward for t in trajectories]
    lengths = [t.length for t in trajectories]

    return {
        "mean_score": sum(scores) / len(scores) if scores else 0.0,
        "max_score": max(scores) if scores else 0.0,
        "min_score": min(scores) if scores else 0.0,
        "mean_reward": sum(rewards) / len(rewards) if rewards else 0.0,
        "mean_length": sum(lengths) / len(lengths) if lengths else 0.0,
        "num_episodes": num_episodes,
    }


def create_random_policy(actions: list[str]) -> PolicyFn:
    """Create a random policy from a list of actions.

    Args:
        actions: List of possible actions

    Returns:
        PolicyFn that randomly selects actions

    Example:
        >>> policy = create_random_policy(["up", "down", "left", "right"])
        >>> action = policy(obs, state)
    """
    import random

    def policy(obs: Observation, state: EnvState) -> str:
        return random.choice(actions)

    return policy


def create_scripted_policy(script: list[str]) -> PolicyFn:
    """Create a scripted policy that follows a fixed sequence.

    Args:
        script: List of actions to execute in order

    Returns:
        PolicyFn that follows the script

    Example:
        >>> policy = create_scripted_policy(["action1", "action2", "action3"])
        >>> trajectory = run_episode(env, task, policy)
    """
    def policy(obs: Observation, state: EnvState) -> str:
        if state.turn < len(script):
            return script[state.turn]
        return script[-1]  # Repeat last action

    return policy


def create_stateful_policy(initial_state: dict, update_fn: Callable) -> PolicyFn:
    """Create a stateful policy with custom update function.

    Args:
        initial_state: Initial policy state
        update_fn: Function(obs, env_state, policy_state) -> (action, new_policy_state)

    Returns:
        PolicyFn with internal state

    Example:
        >>> def update(obs, env_state, policy_state):
        ...     count = policy_state.get("count", 0)
        ...     action = f"step_{count}"
        ...     return action, {"count": count + 1}
        >>> policy = create_stateful_policy({}, update)
    """
    policy_state = [initial_state.copy()]

    def policy(obs: Observation, state: EnvState) -> str:
        action, new_state = update_fn(obs, state, policy_state[0])
        policy_state[0] = new_state
        return action

    return policy


def save_trajectories(trajectories: list[Trajectory], filepath: str) -> None:
    """Save trajectories to a JSON file.

    Args:
        trajectories: List of Trajectory objects
        filepath: Path to save file

    Example:
        >>> save_trajectories(trajectories, "data/trajectories.json")
    """
    import json
    from dataclasses import asdict

    data = [asdict(t) for t in trajectories]

    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_trajectories(filepath: str) -> list[Trajectory]:
    """Load trajectories from a JSON file.

    Args:
        filepath: Path to load file

    Returns:
        List of Trajectory objects

    Example:
        >>> trajectories = load_trajectories("data/trajectories.json")
    """
    import json

    with open(filepath, 'r') as f:
        data = json.load(f)

    trajectories = []
    for item in data:
        # Reconstruct nested objects
        task = Task(**item['task'])
        steps = tuple(Step(**s) for s in item['steps'])
        trajectory = Trajectory(
            task=task,
            steps=steps,
            final_score=item['final_score'],
            metadata=item.get('metadata', {})
        )
        trajectories.append(trajectory)

    return trajectories


def create_replay_policy(trajectory: Trajectory) -> PolicyFn:
    """Create a policy that replays a trajectory's actions.

    Args:
        trajectory: Trajectory to replay

    Returns:
        PolicyFn that replays the trajectory

    Example:
        >>> original_traj = run_episode(env, task, policy)
        >>> replay_policy = create_replay_policy(original_traj)
        >>> new_traj = run_episode(env, task, replay_policy)
    """
    actions = [step.action for step in trajectory.steps]

    def policy(obs: Observation, state: EnvState) -> str:
        if state.turn < len(actions):
            return actions[state.turn]
        return actions[-1] if actions else ""

    return policy
