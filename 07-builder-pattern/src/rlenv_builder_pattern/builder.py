"""Fluent builder API for creating RL environments."""

import json
from pathlib import Path
from typing import Any, Callable, Iterator, Optional
import requests
from jinja2 import Template

from .types import (
    Task,
    Observation,
    StepResult,
    Trajectory,
    RuntimeConfig,
    RuntimeContext,
    DockerRuntimeConfig,
    DockerComposeRuntimeConfig,
    ServiceConfig,
    DatasetFn,
    RuntimeFn,
    ResetFn,
    StepFn,
    ScoreFn,
    HookFn
)


def load_jsonl(path: str) -> Iterator[Task]:
    """Load tasks from JSONL file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with open(file_path, 'r') as f:
        for idx, line in enumerate(f):
            data = json.loads(line)
            yield Task(
                id=data.get("id", f"task_{idx}"),
                prompt=data.get("prompt", ""),
                metadata=data.get("metadata", {}),
                expected_output=data.get("expected_output"),
                test_cases=data.get("test_cases", [])
            )


def render_template(template: str, **kwargs) -> str:
    """Render Jinja2 template."""
    tmpl = Template(template)
    return tmpl.render(**kwargs)


def http_step(base_url: str, endpoint: str, action: str,
              response_parser: Optional[Callable] = None) -> StepResult:
    """Execute HTTP-based step."""
    url = f"{base_url}{endpoint}"

    try:
        # Try to parse action as JSON
        try:
            action_data = json.loads(action)
        except json.JSONDecodeError:
            action_data = {"action": action}

        response = requests.post(url, json=action_data, timeout=30)
        response.raise_for_status()

        result_data = response.json()

        # Parse response if parser provided
        if response_parser:
            result_data = response_parser(result_data)

        observation = Observation(
            content=result_data.get("output", str(result_data)),
            metadata=result_data.get("metadata", {})
        )

        return StepResult(
            observation=observation,
            reward=result_data.get("reward", 0.0),
            done=result_data.get("done", False),
            info=result_data.get("info", {})
        )

    except Exception as e:
        return StepResult(
            observation=Observation(content=f"Error: {str(e)}"),
            reward=-1.0,
            done=True,
            info={"error": str(e)}
        )


class Env:
    """RL Environment built from builder."""

    def __init__(
        self,
        name: str,
        max_turns: int,
        runtime_fn: RuntimeFn,
        dataset_fn: DatasetFn,
        reset_fn: ResetFn,
        step_fn: StepFn,
        score_fn: Optional[ScoreFn] = None,
        hooks: Optional[dict[str, HookFn]] = None
    ):
        self.name = name
        self.max_turns = max_turns
        self.runtime_fn = runtime_fn
        self.dataset_fn = dataset_fn
        self.reset_fn = reset_fn
        self.step_fn = step_fn
        self.score_fn = score_fn
        self.hooks = hooks or {}

        self._current_task: Optional[Task] = None
        self._runtime_context: Optional[RuntimeContext] = None
        self._turn_count = 0

    def get_runtime_config(self, task: Task) -> RuntimeConfig:
        """Get runtime configuration for a task."""
        return self.runtime_fn(task)

    def reset(self, task: Task, runtime_context: RuntimeContext) -> Observation:
        """Reset environment for a new task."""
        self._current_task = task
        self._runtime_context = runtime_context
        self._turn_count = 0

        # Call on_ready hook if present
        if "on_ready" in self.hooks:
            self.hooks["on_ready"](task, runtime_context)

        return self.reset_fn(task, runtime_context)

    def step(self, action: str) -> StepResult:
        """Execute a step in the environment."""
        if self._runtime_context is None:
            raise RuntimeError("Environment not reset")

        self._turn_count += 1
        result = self.step_fn(action, self._runtime_context)

        # Check if max turns reached
        if self._turn_count >= self.max_turns:
            result.done = True

        return result

    def score(self, trajectory: Trajectory) -> float:
        """Score a trajectory."""
        if self.score_fn:
            return self.score_fn(trajectory)
        return trajectory.final_reward

    def cleanup(self) -> None:
        """Cleanup environment."""
        if "on_end" in self.hooks and self._current_task and self._runtime_context:
            self.hooks["on_end"](self._current_task, self._runtime_context)

    def get_dataset(self) -> Iterator[Task]:
        """Get dataset iterator."""
        return self.dataset_fn()


class EnvBuilder:
    """Fluent builder for creating RL environments."""

    def __init__(self, name: str):
        self._name = name
        self._max_turns = 10
        self._runtime_fn: Optional[RuntimeFn] = None
        self._dataset_fn: Optional[DatasetFn] = None
        self._reset_fn: Optional[ResetFn] = None
        self._step_fn: Optional[StepFn] = None
        self._score_fn: Optional[ScoreFn] = None
        self._hooks: dict[str, HookFn] = {}

    def with_max_turns(self, n: int) -> "EnvBuilder":
        """Set maximum turns per episode."""
        self._max_turns = n
        return self

    def with_docker_runtime(self, image: str, **kwargs) -> "EnvBuilder":
        """Configure static Docker runtime."""
        self._runtime_fn = lambda t: DockerRuntimeConfig(image=image, **kwargs)
        return self

    def with_dynamic_runtime(self, fn: Callable[[Task], RuntimeConfig]) -> "EnvBuilder":
        """Configure dynamic runtime based on task."""
        self._runtime_fn = fn
        return self

    def with_compose_runtime(self, compose_file: str, main_service: str = "app") -> "EnvBuilder":
        """Configure Docker Compose runtime."""
        self._runtime_fn = lambda t: DockerComposeRuntimeConfig(
            compose_file=compose_file,
            main_service=main_service
        )
        return self

    def with_dataset(self, fn: Callable[[], Iterator[Task]]) -> "EnvBuilder":
        """Configure dataset function."""
        self._dataset_fn = fn
        return self

    def with_jsonl_dataset(self, path: str) -> "EnvBuilder":
        """Configure JSONL dataset."""
        self._dataset_fn = lambda: load_jsonl(path)
        return self

    def with_reset(self, fn: Callable[[Task, RuntimeContext], Observation]) -> "EnvBuilder":
        """Configure reset function."""
        self._reset_fn = fn
        return self

    def with_prompt_template(self, template: str) -> "EnvBuilder":
        """Use Jinja2 template for reset observation."""
        self._reset_fn = lambda t, r: Observation(
            content=render_template(template, task=t, runtime=r)
        )
        return self

    def with_step(self, fn: Callable[[str, RuntimeContext], StepResult]) -> "EnvBuilder":
        """Configure step function."""
        self._step_fn = fn
        return self

    def with_http_step(self, endpoint: str,
                       response_parser: Optional[Callable] = None) -> "EnvBuilder":
        """Configure HTTP-based step."""
        def step_impl(action: str, runtime: RuntimeContext) -> StepResult:
            if not runtime.main_url:
                return StepResult(
                    observation=Observation(content="Error: No main URL available"),
                    reward=-1.0,
                    done=True,
                    info={"error": "no_main_url"}
                )
            return http_step(runtime.main_url, endpoint, action, response_parser)

        self._step_fn = step_impl
        return self

    def with_score(self, fn: Callable[[Trajectory], float]) -> "EnvBuilder":
        """Configure scoring function."""
        self._score_fn = fn
        return self

    def on_ready(self, fn: HookFn) -> "EnvBuilder":
        """Add on_ready hook."""
        self._hooks["on_ready"] = fn
        return self

    def on_end(self, fn: HookFn) -> "EnvBuilder":
        """Add on_end hook."""
        self._hooks["on_end"] = fn
        return self

    def build(self) -> Env:
        """Build the environment."""
        if not all([self._runtime_fn, self._dataset_fn, self._reset_fn, self._step_fn]):
            missing = []
            if not self._runtime_fn:
                missing.append("runtime")
            if not self._dataset_fn:
                missing.append("dataset")
            if not self._reset_fn:
                missing.append("reset")
            if not self._step_fn:
                missing.append("step")
            raise ValueError(f"Missing required configuration: {', '.join(missing)}")

        return Env(
            name=self._name,
            max_turns=self._max_turns,
            runtime_fn=self._runtime_fn,
            dataset_fn=self._dataset_fn,
            reset_fn=self._reset_fn,
            step_fn=self._step_fn,
            score_fn=self._score_fn,
            hooks=self._hooks
        )


def env(name: str) -> EnvBuilder:
    """Create a new environment builder.

    Args:
        name: Name of the environment

    Returns:
        EnvBuilder instance for method chaining

    Example:
        >>> code_env = (
        ...     env("code_execution")
        ...     .with_max_turns(5)
        ...     .with_docker_runtime("python:3.11")
        ...     .with_jsonl_dataset("tasks.jsonl")
        ...     .with_prompt_template("Solve: {{ task.prompt }}")
        ...     .with_http_step("/execute")
        ...     .build()
        ... )
    """
    return EnvBuilder(name)
