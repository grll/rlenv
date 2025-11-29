"""Base environment class for mixin composition."""

from typing import Iterator, Optional
from .types import Task, Observation, StepResult, RuntimeConfig, RuntimeContext


class BaseEnv:
    """
    Minimal base class for RL environments.

    Designed to be composed with mixins to add functionality:
    - Runtime mixins (Docker, Compose, etc.)
    - Dataset mixins (JSONL, HuggingFace, etc.)
    - Step behavior mixins (HTTP, CodeExecution, etc.)
    - Scoring mixins (various reward functions)
    """

    name: str = "base"
    max_turns: int = 10

    def __init__(self):
        """Initialize base environment."""
        self._current_task: Optional[Task] = None
        self._current_runtime: Optional[RuntimeContext] = None
        self._turn_count: int = 0

    def get_runtime(self, task: Task) -> RuntimeConfig:
        """
        Get runtime configuration for a task.
        Override via RuntimeMixin.
        """
        raise NotImplementedError("Must use a RuntimeMixin to provide get_runtime()")

    def get_dataset(self) -> Iterator[Task]:
        """
        Get dataset iterator.
        Override via DatasetMixin.
        """
        raise NotImplementedError("Must use a DatasetMixin to provide get_dataset()")

    def reset(self, task: Task, runtime: RuntimeContext) -> Observation:
        """
        Reset environment with a new task.
        Override in subclass or via StepMixin.
        """
        self._current_task = task
        self._current_runtime = runtime
        self._turn_count = 0
        return Observation(content=task.prompt)

    def step(self, action: str, runtime: RuntimeContext) -> StepResult:
        """
        Execute an action and return the result.
        Override via StepMixin.
        """
        raise NotImplementedError("Must use a StepMixin to provide step()")

    def compute_reward(self, task: Task, action: str, result: dict) -> float:
        """
        Compute reward for an action.
        Override via ScoringMixin.
        """
        return 0.0

    def check_done(self, task: Task, result: dict) -> bool:
        """
        Check if episode is done.
        Override in subclass or via mixin.
        """
        self._turn_count += 1
        if self._turn_count >= self.max_turns:
            return True
        return result.get("done", False)

    def cleanup(self, runtime: RuntimeContext):
        """
        Cleanup after episode.
        Override in subclass if needed.
        """
        pass
