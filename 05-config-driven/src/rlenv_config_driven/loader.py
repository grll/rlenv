"""Configuration loading and validation."""

import yaml
import json
from pathlib import Path
from typing import Any
import importlib

from .schema import EnvConfigSchema
from .types import TaskDict, DatasetType


def load_env_config(path: str | Path) -> EnvConfigSchema:
    """Load environment configuration from YAML or JSON file.

    Args:
        path: Path to configuration file

    Returns:
        Validated environment configuration

    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If config is invalid
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    # Read file content
    with open(path, 'r') as f:
        content = f.read()

    # Parse based on extension
    if path.suffix in ['.yaml', '.yml']:
        config_data = yaml.safe_load(content)
    elif path.suffix == '.json':
        config_data = json.loads(content)
    else:
        raise ValueError(f"Unsupported config file format: {path.suffix}")

    # Validate with Pydantic
    try:
        config = EnvConfigSchema(**config_data)
        return config
    except Exception as e:
        raise ValueError(f"Invalid configuration: {e}")


def load_dataset(config: EnvConfigSchema) -> list[TaskDict]:
    """Load dataset based on configuration.

    Args:
        config: Environment configuration

    Returns:
        List of tasks

    Raises:
        ValueError: If dataset cannot be loaded
    """
    dataset_config = config.dataset

    if dataset_config.type == DatasetType.JSONL:
        return _load_jsonl(dataset_config.path, dataset_config.params)
    elif dataset_config.type == DatasetType.JSON:
        return _load_json(dataset_config.path, dataset_config.params)
    elif dataset_config.type == DatasetType.CSV:
        return _load_csv(dataset_config.path, dataset_config.params)
    elif dataset_config.type == DatasetType.FUNCTION:
        return _load_from_function(dataset_config.function, dataset_config.params)
    else:
        raise ValueError(f"Unsupported dataset type: {dataset_config.type}")


def _load_jsonl(path: str, params: dict[str, Any]) -> list[TaskDict]:
    """Load tasks from JSONL file.

    Args:
        path: Path to JSONL file
        params: Additional parameters

    Returns:
        List of tasks
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    tasks = []
    with open(path, 'r') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                task = json.loads(line)
                # Ensure task has required fields
                if 'id' not in task:
                    task['id'] = f"task_{i}"
                tasks.append(task)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {i + 1}: {e}")

    return tasks


def _load_json(path: str, params: dict[str, Any]) -> list[TaskDict]:
    """Load tasks from JSON file.

    Args:
        path: Path to JSON file
        params: Additional parameters

    Returns:
        List of tasks
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with open(path, 'r') as f:
        data = json.load(f)

    # Handle both list and dict formats
    if isinstance(data, list):
        tasks = data
    elif isinstance(data, dict):
        # If dict, look for 'tasks' key or use values
        tasks = data.get('tasks', list(data.values()))
    else:
        raise ValueError(f"Invalid JSON format: expected list or dict")

    # Ensure tasks have IDs
    for i, task in enumerate(tasks):
        if 'id' not in task:
            task['id'] = f"task_{i}"

    return tasks


def _load_csv(path: str, params: dict[str, Any]) -> list[TaskDict]:
    """Load tasks from CSV file.

    Args:
        path: Path to CSV file
        params: Additional parameters (e.g., column mappings)

    Returns:
        List of tasks
    """
    import csv

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    # Get column mappings from params
    id_col = params.get('id_column', 'id')
    prompt_col = params.get('prompt_column', 'prompt')

    tasks = []
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            task = TaskDict(
                id=row.get(id_col, f"task_{i}"),
                prompt=row.get(prompt_col, ''),
                metadata={k: v for k, v in row.items() if k not in [id_col, prompt_col]}
            )
            tasks.append(task)

    return tasks


def _load_from_function(function_spec: str, params: dict[str, Any]) -> list[TaskDict]:
    """Load tasks from a Python function.

    Args:
        function_spec: Function specification in format "module:function"
        params: Parameters to pass to the function

    Returns:
        List of tasks
    """
    try:
        module_name, function_name = function_spec.split(':')
    except ValueError:
        raise ValueError(f"Invalid function spec: {function_spec}. Expected format: 'module:function'")

    try:
        module = importlib.import_module(module_name)
        function = getattr(module, function_name)
    except ImportError as e:
        raise ValueError(f"Failed to import module {module_name}: {e}")
    except AttributeError as e:
        raise ValueError(f"Function {function_name} not found in module {module_name}: {e}")

    # Call the function with params
    try:
        tasks = function(**params)
    except TypeError as e:
        raise ValueError(f"Failed to call {function_spec} with params {params}: {e}")

    if not isinstance(tasks, list):
        raise ValueError(f"Function {function_spec} must return a list of tasks")

    # Ensure tasks have IDs
    for i, task in enumerate(tasks):
        if isinstance(task, dict) and 'id' not in task:
            task['id'] = f"task_{i}"

    return tasks


def load_step_function(function_spec: str):
    """Load a step execution function.

    Args:
        function_spec: Function specification in format "module:function"

    Returns:
        Function object
    """
    try:
        module_name, function_name = function_spec.split(':')
    except ValueError:
        raise ValueError(f"Invalid function spec: {function_spec}. Expected format: 'module:function'")

    try:
        module = importlib.import_module(module_name)
        function = getattr(module, function_name)
    except ImportError as e:
        raise ValueError(f"Failed to import module {module_name}: {e}")
    except AttributeError as e:
        raise ValueError(f"Function {function_name} not found in module {module_name}: {e}")

    return function


def create_env_from_config(config: EnvConfigSchema) -> "ConfigDrivenEnv":
    """Create an environment instance from configuration.

    Args:
        config: Environment configuration

    Returns:
        ConfigDrivenEnv instance
    """
    from .env import ConfigDrivenEnv
    return ConfigDrivenEnv(config)


def save_config(config: EnvConfigSchema, path: str | Path) -> None:
    """Save environment configuration to file.

    Args:
        config: Environment configuration
        path: Output path
    """
    path = Path(path)

    # Convert config to dict
    config_dict = config.model_dump(exclude_none=True)

    # Save based on extension
    if path.suffix in ['.yaml', '.yml']:
        with open(path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
    elif path.suffix == '.json':
        with open(path, 'w') as f:
            json.dump(config_dict, f, indent=2)
    else:
        raise ValueError(f"Unsupported config file format: {path.suffix}")
