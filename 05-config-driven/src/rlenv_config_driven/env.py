"""Config-driven RL environment implementation."""

import requests
from typing import Any
from pathlib import Path

from .schema import EnvConfigSchema
from .types import (
    TaskDict, StepDict, TrajectoryDict, ResetResult, StepResult,
    StepType, ScoringType
)
from .templates import TemplateEngine
from .runtime import RuntimeManager
from .loader import load_dataset, load_step_function


class ConfigDrivenEnv:
    """Config-driven RL environment.

    This environment is configured entirely through YAML/JSON files,
    allowing for flexible task definitions, runtime configurations,
    and scoring mechanisms.
    """

    def __init__(self, config: EnvConfigSchema):
        """Initialize environment.

        Args:
            config: Environment configuration
        """
        self.config = config
        self.template_engine = TemplateEngine()
        self.runtime_manager = RuntimeManager(config.runtime, self.template_engine)

        # Current state
        self.current_task: TaskDict | None = None
        self.current_turn: int = 0
        self.trajectory_steps: list[StepDict] = []

        # Load dataset
        self.tasks = load_dataset(config)

        # Load step function if using function-based step
        self.step_function = None
        if config.step.type == StepType.FUNCTION:
            self.step_function = load_step_function(config.step.function)

    def get_dataset(self) -> list[TaskDict]:
        """Get the dataset of tasks.

        Returns:
            List of tasks
        """
        return self.tasks

    def reset(self, task: TaskDict | None = None) -> ResetResult:
        """Reset the environment for a new episode.

        Args:
            task: Task to reset with (if None, will not start runtime)

        Returns:
            Reset result with initial observation
        """
        # Clean up previous runtime
        if self.current_task is not None:
            self.runtime_manager.stop()

        # Set current task
        self.current_task = task
        self.current_turn = 0
        self.trajectory_steps = []

        if task is None:
            return ResetResult(
                observation="",
                info={}
            )

        # Start runtime for this task
        runtime_info = self.runtime_manager.start(task)

        # Run setup commands if specified
        for cmd in self.config.reset.setup_commands:
            rendered_cmd = self.template_engine.render_if_template(
                cmd,
                {'task': task}
            )
            self.runtime_manager.execute_command(rendered_cmd)

        # Generate initial prompt
        context = {
            'task': task,
            'runtime': runtime_info,
        }

        observation = self.template_engine.render(
            self.config.reset.prompt_template,
            context
        )

        return ResetResult(
            observation=observation,
            info={
                'task_id': task.get('id', 'unknown'),
                'runtime': runtime_info,
            }
        )

    def step(self, action: str) -> StepResult:
        """Execute one step in the environment.

        Args:
            action: Action to take (typically LLM-generated text)

        Returns:
            Step result with observation, reward, done, truncated, info
        """
        if self.current_task is None:
            raise RuntimeError("Environment not reset. Call reset() first.")

        self.current_turn += 1

        # Execute action based on step type
        if self.config.step.type == StepType.HTTP:
            response = self._execute_http_step(action)
        elif self.config.step.type == StepType.FUNCTION:
            response = self._execute_function_step(action)
        elif self.config.step.type == StepType.SHELL:
            response = self._execute_shell_step(action)
        else:
            raise ValueError(f"Unsupported step type: {self.config.step.type}")

        # Parse response to extract observation, reward, done
        context = {
            'task': self.current_task,
            'action': action,
            'response': response,
            'turn': self.current_turn,
        }

        # Extract observation
        if self.config.step.observation_template:
            observation = self.template_engine.render(
                self.config.step.observation_template,
                context
            )
        else:
            # Default: use response as observation
            observation = str(response)

        # Check if done
        done = False
        if self.config.step.done_condition:
            done = self.template_engine.evaluate_expression(
                self.config.step.done_condition,
                context
            )

        # Compute reward
        reward = 0.0
        if self.config.step.reward_rules:
            reward = self.template_engine.compute_reward(
                [rule.model_dump() for rule in self.config.step.reward_rules],
                context
            )

        # Check if truncated (max turns reached)
        truncated = self.current_turn >= self.config.max_turns

        # Record step in trajectory
        step_dict = StepDict(
            action=action,
            observation=observation,
            reward=reward,
            done=done,
            info={'response': response}
        )
        self.trajectory_steps.append(step_dict)

        return StepResult(
            observation=observation,
            reward=reward,
            done=done,
            truncated=truncated,
            info={'response': response, 'turn': self.current_turn}
        )

    def _execute_http_step(self, action: str) -> dict[str, Any]:
        """Execute HTTP step.

        Args:
            action: Action to execute

        Returns:
            Response data
        """
        # Build request
        context = {
            'task': self.current_task,
            'action': action,
            'turn': self.current_turn,
        }

        # Get endpoint
        runtime_info = self.runtime_manager.runtime_info
        if not runtime_info or not runtime_info['endpoint']:
            raise RuntimeError("No runtime endpoint available")

        base_url = runtime_info['endpoint']
        endpoint = self.config.step.endpoint

        url = f"{base_url.rstrip('/')}/{endpoint.lstrip('/')}"

        # Build request body
        if self.config.step.request_template:
            request_data = self.template_engine.render_if_template(
                self.config.step.request_template,
                context
            )
        else:
            request_data = {'action': action}

        # Make request
        method = self.config.step.method.upper()

        try:
            if method == 'POST':
                response = requests.post(url, json=request_data, timeout=30)
            elif method == 'GET':
                response = requests.get(url, params=request_data, timeout=30)
            elif method == 'PUT':
                response = requests.put(url, json=request_data, timeout=30)
            else:
                raise ValueError(f"Unsupported HTTP method: {method}")

            response.raise_for_status()

            # Try to parse as JSON
            try:
                return response.json()
            except ValueError:
                return {'output': response.text}

        except requests.RequestException as e:
            return {
                'error': str(e),
                'success': False,
                'output': ''
            }

    def _execute_function_step(self, action: str) -> dict[str, Any]:
        """Execute function step.

        Args:
            action: Action to execute

        Returns:
            Response data
        """
        if not self.step_function:
            raise RuntimeError("Step function not loaded")

        context = {
            'task': self.current_task,
            'action': action,
            'turn': self.current_turn,
            'runtime': self.runtime_manager.runtime_info,
        }

        try:
            result = self.step_function(action, context)
            if not isinstance(result, dict):
                result = {'output': str(result)}
            return result
        except Exception as e:
            return {
                'error': str(e),
                'success': False,
                'output': ''
            }

    def _execute_shell_step(self, action: str) -> dict[str, Any]:
        """Execute shell step.

        Args:
            action: Action to execute

        Returns:
            Response data
        """
        context = {
            'task': self.current_task,
            'action': action,
            'turn': self.current_turn,
        }

        # Render command template
        command = self.template_engine.render(
            self.config.step.command,
            context
        )

        # Execute in runtime
        stdout, stderr, return_code = self.runtime_manager.execute_command(command)

        return {
            'output': stdout,
            'error': stderr,
            'return_code': return_code,
            'success': return_code == 0
        }

    def score(self, trajectory: TrajectoryDict) -> float:
        """Score a trajectory based on configuration.

        Args:
            trajectory: Trajectory to score

        Returns:
            Score
        """
        scoring_type = self.config.scoring.type

        if scoring_type == ScoringType.FINAL_REWARD:
            # Use reward from final step
            if trajectory['steps']:
                return trajectory['steps'][-1]['reward']
            return 0.0

        elif scoring_type == ScoringType.CUMULATIVE:
            # Sum all rewards
            return sum(step['reward'] for step in trajectory['steps'])

        elif scoring_type == ScoringType.AVERAGE:
            # Average all rewards
            if trajectory['steps']:
                return sum(step['reward'] for step in trajectory['steps']) / len(trajectory['steps'])
            return 0.0

        elif scoring_type == ScoringType.CUSTOM:
            # Evaluate custom expression
            if not self.config.scoring.expression:
                raise ValueError("Custom scoring requires expression")

            context = {
                'trajectory': trajectory,
                'steps': trajectory['steps'],
                'task': trajectory['task'],
            }

            return float(self.template_engine.evaluate_expression(
                self.config.scoring.expression,
                context
            ))

        else:
            raise ValueError(f"Unsupported scoring type: {scoring_type}")

    def get_trajectory(self) -> TrajectoryDict:
        """Get the current trajectory.

        Returns:
            Current trajectory
        """
        if self.current_task is None:
            raise RuntimeError("No active episode")

        total_reward = sum(step['reward'] for step in self.trajectory_steps)

        # Determine success (if last step was done with positive reward)
        success = False
        if self.trajectory_steps:
            last_step = self.trajectory_steps[-1]
            success = last_step['done'] and last_step['reward'] > 0

        return TrajectoryDict(
            task_id=self.current_task.get('id', 'unknown'),
            task=self.current_task,
            steps=self.trajectory_steps,
            total_reward=total_reward,
            success=success,
            metadata={
                'max_turns': self.config.max_turns,
                'actual_turns': self.current_turn,
            }
        )

    def close(self) -> None:
        """Clean up environment resources."""
        self.runtime_manager.stop()
        self.current_task = None
        self.trajectory_steps = []

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


def run_episode(env: ConfigDrivenEnv, task: TaskDict) -> TrajectoryDict:
    """Run a complete episode for a task.

    This is a helper function that demonstrates the typical episode loop.

    Args:
        env: Environment
        task: Task to run

    Returns:
        Complete trajectory
    """
    # Reset environment
    reset_result = env.reset(task)

    # Initial observation
    observation = reset_result['observation']

    done = False
    truncated = False

    # Episode loop
    while not done and not truncated:
        # In a real setup, this would be an LLM call
        # For demo purposes, we'll just use a simple action
        action = f"Action for turn {env.current_turn + 1}"

        # Step environment
        step_result = env.step(action)

        observation = step_result['observation']
        done = step_result['done']
        truncated = step_result['truncated']

    # Get final trajectory
    trajectory = env.get_trajectory()

    return trajectory
