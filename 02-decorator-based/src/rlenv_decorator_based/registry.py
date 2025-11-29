"""Environment registry for discovering and managing decorated environments."""

from typing import Dict, List, Optional, Type
import importlib
import inspect
import pkgutil
from pathlib import Path

from .decorators import (
    ENV_METADATA_ATTR,
    EnvironmentDefinition,
    extract_environment_definition,
)
from .types import EnvironmentMetadata


class EnvironmentRegistry:
    """Global registry for RL environments."""

    def __init__(self):
        self._environments: Dict[str, EnvironmentDefinition] = {}
        self._classes: Dict[str, Type] = {}

    def register(self, cls: Type, metadata: EnvironmentMetadata) -> None:
        """
        Register an environment class.

        Args:
            cls: The environment class
            metadata: Environment metadata

        Raises:
            ValueError: If an environment with the same name is already registered
        """
        if metadata.name in self._environments:
            raise ValueError(
                f"Environment '{metadata.name}' is already registered. "
                f"Use a different name or unregister the existing environment."
            )

        definition = extract_environment_definition(cls)
        self._environments[metadata.name] = definition
        self._classes[metadata.name] = cls

    def unregister(self, name: str) -> None:
        """
        Unregister an environment.

        Args:
            name: The environment name
        """
        self._environments.pop(name, None)
        self._classes.pop(name, None)

    def get(self, name: str) -> Optional[EnvironmentDefinition]:
        """
        Get an environment definition by name.

        Args:
            name: The environment name

        Returns:
            EnvironmentDefinition or None if not found
        """
        return self._environments.get(name)

    def get_class(self, name: str) -> Optional[Type]:
        """
        Get an environment class by name.

        Args:
            name: The environment name

        Returns:
            Environment class or None if not found
        """
        return self._classes.get(name)

    def list(self) -> List[str]:
        """
        List all registered environment names.

        Returns:
            List of environment names
        """
        return list(self._environments.keys())

    def list_metadata(self) -> List[EnvironmentMetadata]:
        """
        List metadata for all registered environments.

        Returns:
            List of EnvironmentMetadata objects
        """
        return [env.metadata for env in self._environments.values()]

    def clear(self) -> None:
        """Clear all registered environments."""
        self._environments.clear()
        self._classes.clear()

    def discover(self, package_name: str) -> int:
        """
        Discover and register all environments in a package.

        Args:
            package_name: The package to search

        Returns:
            Number of environments discovered

        Example:
            registry.discover("my_environments")
        """
        try:
            package = importlib.import_module(package_name)
        except ImportError as e:
            raise ImportError(f"Could not import package '{package_name}': {e}")

        discovered = 0

        # Handle both regular packages and namespace packages
        if hasattr(package, "__path__"):
            for finder, name, ispkg in pkgutil.walk_packages(
                package.__path__, prefix=f"{package_name}."
            ):
                try:
                    module = importlib.import_module(name)
                    discovered += self._discover_in_module(module)
                except Exception as e:
                    print(f"Warning: Could not import {name}: {e}")
        else:
            discovered = self._discover_in_module(package)

        return discovered

    def _discover_in_module(self, module) -> int:
        """
        Discover environments in a specific module.

        Args:
            module: The module to search

        Returns:
            Number of environments discovered
        """
        discovered = 0
        for name, obj in inspect.getmembers(module, predicate=inspect.isclass):
            if hasattr(obj, ENV_METADATA_ATTR) and obj.__module__ == module.__name__:
                # Environment is already registered via the @env decorator
                discovered += 1
        return discovered

    def discover_from_path(self, path: Path) -> int:
        """
        Discover and register all environments in a directory.

        Args:
            path: Path to directory containing environment modules

        Returns:
            Number of environments discovered
        """
        if not path.is_dir():
            raise ValueError(f"Path {path} is not a directory")

        discovered = 0
        for py_file in path.glob("*.py"):
            if py_file.name.startswith("_"):
                continue

            # Import the module dynamically
            module_name = py_file.stem
            spec = importlib.util.spec_from_file_location(module_name, py_file)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                discovered += self._discover_in_module(module)

        return discovered


# Global singleton registry
_registry = EnvironmentRegistry()


def _register_environment(cls: Type, metadata: EnvironmentMetadata) -> None:
    """Internal function called by the @env decorator."""
    _registry.register(cls, metadata)


def get_registry() -> EnvironmentRegistry:
    """Get the global environment registry."""
    return _registry


def get_environment(name: str) -> Optional[EnvironmentDefinition]:
    """
    Get an environment definition by name.

    Args:
        name: The environment name

    Returns:
        EnvironmentDefinition or None if not found
    """
    return _registry.get(name)


def list_environments() -> List[str]:
    """
    List all registered environment names.

    Returns:
        List of environment names
    """
    return _registry.list()


def discover_environments(package_or_path: str) -> int:
    """
    Discover and register environments from a package or directory.

    Args:
        package_or_path: Package name or directory path

    Returns:
        Number of environments discovered
    """
    path = Path(package_or_path)
    if path.exists():
        return _registry.discover_from_path(path)
    else:
        return _registry.discover(package_or_path)
