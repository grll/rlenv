"""Plugin base classes and registry for the RL environment framework."""

from abc import ABC, abstractmethod
from typing import Dict, Type, Iterator, TYPE_CHECKING
from .types import Task, RuntimeConfig, RuntimeContext, StepResult, Trajectory, Observation

if TYPE_CHECKING:
    from .env import Env


class Plugin(ABC):
    """Base class for all plugins."""
    name: str = "base_plugin"

    @abstractmethod
    def setup(self, env: "Env") -> None:
        """Called when plugin is attached to environment."""
        pass


class RuntimePlugin(Plugin):
    """Plugin for providing runtime configuration."""

    @abstractmethod
    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Get runtime configuration for a task.

        Args:
            task: The task to get runtime configuration for

        Returns:
            RuntimeConfig for the task
        """
        pass


class DatasetPlugin(Plugin):
    """Plugin for loading datasets."""

    @abstractmethod
    def get_dataset(self) -> Iterator[Task]:
        """Get an iterator over tasks in the dataset.

        Returns:
            Iterator yielding Task objects
        """
        pass

    @abstractmethod
    def get_task_count(self) -> int:
        """Get the total number of tasks in the dataset.

        Returns:
            Number of tasks
        """
        pass


class StepPlugin(Plugin):
    """Plugin for step execution."""

    @abstractmethod
    def step(self, action: str, runtime: RuntimeContext) -> StepResult:
        """Execute an action in the environment.

        Args:
            action: The action to execute
            runtime: The runtime context

        Returns:
            StepResult containing observation, reward, done flag, and info
        """
        pass


class ScoringPlugin(Plugin):
    """Plugin for trajectory scoring."""

    @abstractmethod
    def score(self, trajectory: Trajectory) -> float:
        """Score a trajectory.

        Args:
            trajectory: The trajectory to score

        Returns:
            Score value (typically 0.0 to 1.0)
        """
        pass


class MiddlewarePlugin(Plugin):
    """Plugin for intercepting/modifying behavior."""

    def before_reset(self, task: Task, runtime: RuntimeContext) -> None:
        """Called before environment reset.

        Args:
            task: The task being reset for
            runtime: The runtime context
        """
        pass

    def after_reset(self, task: Task, runtime: RuntimeContext, obs: Observation) -> Observation:
        """Called after environment reset.

        Args:
            task: The task that was reset for
            runtime: The runtime context
            obs: The initial observation

        Returns:
            Modified observation (or original)
        """
        return obs

    def before_step(self, action: str, runtime: RuntimeContext) -> str:
        """Called before a step is executed.

        Args:
            action: The action to be executed
            runtime: The runtime context

        Returns:
            Modified action (or original)
        """
        return action

    def after_step(self, action: str, runtime: RuntimeContext, result: StepResult) -> StepResult:
        """Called after a step is executed.

        Args:
            action: The action that was executed
            runtime: The runtime context
            result: The step result

        Returns:
            Modified step result (or original)
        """
        return result

    def setup(self, env: "Env") -> None:
        """Default setup for middleware."""
        pass


class PluginRegistry:
    """Registry for managing plugins."""
    _plugins: Dict[str, Type[Plugin]] = {}

    @classmethod
    def register(cls, name: str):
        """Decorator to register a plugin.

        Args:
            name: Name to register the plugin under

        Returns:
            Decorator function

        Example:
            @PluginRegistry.register("my_plugin")
            class MyPlugin(Plugin):
                ...
        """
        def decorator(plugin_cls: Type[Plugin]):
            plugin_cls.name = name
            cls._plugins[name] = plugin_cls
            return plugin_cls
        return decorator

    @classmethod
    def get(cls, name: str) -> Type[Plugin]:
        """Get a plugin class by name.

        Args:
            name: Name of the plugin

        Returns:
            Plugin class

        Raises:
            KeyError: If plugin not found
        """
        if name not in cls._plugins:
            raise KeyError(f"Plugin '{name}' not found. Available plugins: {cls.list_plugins()}")
        return cls._plugins[name]

    @classmethod
    def list_plugins(cls) -> list[str]:
        """List all registered plugin names.

        Returns:
            List of plugin names
        """
        return list(cls._plugins.keys())

    @classmethod
    def create(cls, name: str, *args, **kwargs) -> Plugin:
        """Create an instance of a plugin by name.

        Args:
            name: Name of the plugin
            *args: Positional arguments for plugin constructor
            **kwargs: Keyword arguments for plugin constructor

        Returns:
            Plugin instance
        """
        plugin_cls = cls.get(name)
        return plugin_cls(*args, **kwargs)

    @classmethod
    def clear(cls) -> None:
        """Clear all registered plugins (mainly for testing)."""
        cls._plugins.clear()
