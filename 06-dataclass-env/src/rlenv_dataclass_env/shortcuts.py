"""
Shortcut functions for common patterns in RL environments.

These helper functions reduce boilerplate and make it easy to create
standard environment components.
"""

import json
import yaml
import requests
from pathlib import Path
from typing import Iterator, Callable, Dict, Any, Optional
from .types import (
    Task,
    Observation,
    StepResult,
    DockerRuntimeConfig,
    DockerComposeRuntimeConfig,
    ServiceConfig
)


# ============================================================================
# HTTP Communication Shortcuts
# ============================================================================

def http_step(
    url: str,
    endpoint: str,
    action: str,
    method: str = "POST",
    timeout: int = 30,
    headers: Optional[Dict[str, str]] = None
) -> StepResult:
    """
    Common HTTP step implementation.

    Makes an HTTP request to a service endpoint and converts the response
    to a StepResult.

    Args:
        url: Base URL of the service
        endpoint: API endpoint (e.g., "/step", "/execute")
        action: Action to send to the service
        method: HTTP method (default: POST)
        timeout: Request timeout in seconds
        headers: Additional HTTP headers

    Returns:
        StepResult with observation, reward, done status

    Example:
        >>> result = http_step("http://localhost:8000", "/execute", "print('hello')")
    """
    full_url = f"{url.rstrip('/')}/{endpoint.lstrip('/')}"

    request_headers = headers or {}
    if "Content-Type" not in request_headers:
        request_headers["Content-Type"] = "application/json"

    try:
        if method.upper() == "POST":
            response = requests.post(
                full_url,
                json={"action": action},
                timeout=timeout,
                headers=request_headers
            )
        elif method.upper() == "GET":
            response = requests.get(
                full_url,
                params={"action": action},
                timeout=timeout,
                headers=request_headers
            )
        else:
            raise ValueError(f"Unsupported HTTP method: {method}")

        response.raise_for_status()
        data = response.json()

        return StepResult(
            observation=Observation(
                content=data.get("output", data.get("observation", "")),
                metadata=data.get("metadata", {})
            ),
            reward=float(data.get("reward", 0.0)),
            done=bool(data.get("done", False)),
            info=data.get("info", {})
        )

    except requests.Timeout:
        return StepResult(
            observation=Observation(content="Error: Request timeout"),
            reward=0.0,
            done=True,
            info={"error": "timeout"}
        )
    except requests.RequestException as e:
        return StepResult(
            observation=Observation(content=f"Error: {str(e)}"),
            reward=0.0,
            done=True,
            info={"error": str(e)}
        )
    except Exception as e:
        return StepResult(
            observation=Observation(content=f"Error: {str(e)}"),
            reward=0.0,
            done=True,
            info={"error": str(e)}
        )


def http_reset(
    url: str,
    endpoint: str = "/reset",
    task: Optional[Task] = None,
    timeout: int = 30
) -> Observation:
    """
    Common HTTP reset implementation.

    Args:
        url: Base URL of the service
        endpoint: Reset endpoint
        task: Task to send to the service
        timeout: Request timeout in seconds

    Returns:
        Initial observation
    """
    full_url = f"{url.rstrip('/')}/{endpoint.lstrip('/')}"

    try:
        payload = {}
        if task:
            payload = {
                "task_id": task.id,
                "prompt": task.prompt,
                "metadata": task.metadata
            }

        response = requests.post(full_url, json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()

        return Observation(
            content=data.get("observation", data.get("output", "")),
            metadata=data.get("metadata", {})
        )

    except Exception as e:
        return Observation(
            content=f"Error during reset: {str(e)}",
            metadata={"error": str(e)}
        )


def http_health_check(url: str, endpoint: str = "/health", timeout: int = 5) -> bool:
    """
    Check if a service is healthy via HTTP.

    Args:
        url: Base URL of the service
        endpoint: Health check endpoint
        timeout: Request timeout in seconds

    Returns:
        True if service is healthy, False otherwise
    """
    try:
        full_url = f"{url.rstrip('/')}/{endpoint.lstrip('/')}"
        response = requests.get(full_url, timeout=timeout)
        return response.status_code == 200
    except Exception:
        return False


# ============================================================================
# Dataset Loading Shortcuts
# ============================================================================

def load_jsonl(path: str) -> Iterator[Task]:
    """
    Load tasks from JSONL file.

    Each line should be a JSON object with at least 'id' and 'prompt' fields.

    Args:
        path: Path to JSONL file

    Yields:
        Task objects

    Example:
        >>> for task in load_jsonl("tasks.jsonl"):
        ...     print(task.id)
    """
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with open(path_obj, 'r') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                data = json.loads(line)
                yield Task(
                    id=data.get("id", f"task_{line_num}"),
                    prompt=data["prompt"],
                    metadata=data.get("metadata", {}),
                    expected_output=data.get("expected_output")
                )
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at line {line_num}: {e}")
            except KeyError as e:
                raise ValueError(f"Missing required field {e} at line {line_num}")


def load_json(path: str) -> Iterator[Task]:
    """
    Load tasks from JSON file.

    File should contain a list of task objects.

    Args:
        path: Path to JSON file

    Yields:
        Task objects
    """
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with open(path_obj, 'r') as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("JSON file must contain a list of tasks")

    for idx, item in enumerate(data):
        yield Task(
            id=item.get("id", f"task_{idx}"),
            prompt=item["prompt"],
            metadata=item.get("metadata", {}),
            expected_output=item.get("expected_output")
        )


def load_yaml(path: str) -> Iterator[Task]:
    """
    Load tasks from YAML file.

    File should contain a list of task objects.

    Args:
        path: Path to YAML file

    Yields:
        Task objects
    """
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with open(path_obj, 'r') as f:
        data = yaml.safe_load(f)

    if not isinstance(data, list):
        raise ValueError("YAML file must contain a list of tasks")

    for idx, item in enumerate(data):
        yield Task(
            id=item.get("id", f"task_{idx}"),
            prompt=item["prompt"],
            metadata=item.get("metadata", {}),
            expected_output=item.get("expected_output")
        )


# ============================================================================
# Runtime Configuration Shortcuts
# ============================================================================

def docker_runtime(
    image: str,
    ports: Optional[Dict[str, int]] = None,
    environment: Optional[Dict[str, str]] = None,
    volumes: Optional[list] = None,
    command: Optional[str] = None,
    **kwargs
) -> Callable[[Task], DockerRuntimeConfig]:
    """
    Create a simple Docker runtime function.

    Args:
        image: Docker image to use
        ports: Port mappings
        environment: Environment variables
        volumes: Volume mounts
        command: Command to run
        **kwargs: Additional DockerRuntimeConfig parameters

    Returns:
        Function that returns DockerRuntimeConfig

    Example:
        >>> runtime_fn = docker_runtime(
        ...     image="python:3.11",
        ...     ports={"8000": 8000},
        ...     environment={"DEBUG": "1"}
        ... )
    """
    def _runtime(task: Task) -> DockerRuntimeConfig:
        return DockerRuntimeConfig(
            image=image,
            ports=ports or {},
            environment=environment or {},
            volumes=volumes or [],
            command=command,
            **kwargs
        )
    return _runtime


def dynamic_docker_runtime(
    image_template: str,
    ports: Optional[Dict[str, int]] = None,
    environment_template: Optional[Dict[str, str]] = None,
    **kwargs
) -> Callable[[Task], DockerRuntimeConfig]:
    """
    Create runtime with dynamic image based on task metadata.

    Args:
        image_template: Image template with {placeholders} for task metadata
        ports: Port mappings
        environment_template: Environment variables with {placeholders}
        **kwargs: Additional DockerRuntimeConfig parameters

    Returns:
        Function that returns DockerRuntimeConfig based on task

    Example:
        >>> runtime_fn = dynamic_docker_runtime(
        ...     image_template="python:{python_version}",
        ...     environment_template={"MODEL": "{model_name}"}
        ... )
        >>> # Task with metadata {"python_version": "3.11", "model_name": "gpt-4"}
        >>> # will use image "python:3.11" and env {"MODEL": "gpt-4"}
    """
    def _runtime(task: Task) -> DockerRuntimeConfig:
        # Format image with task metadata
        image = image_template.format(**task.metadata)

        # Format environment variables
        environment = {}
        if environment_template:
            for key, value in environment_template.items():
                environment[key] = value.format(**task.metadata)

        return DockerRuntimeConfig(
            image=image,
            ports=ports or {},
            environment=environment,
            **kwargs
        )
    return _runtime


def compose_runtime(
    compose_file: str,
    main_service: str = "main",
    project_name: Optional[str] = None
) -> Callable[[Task], DockerComposeRuntimeConfig]:
    """
    Create a Docker Compose runtime function.

    Args:
        compose_file: Path to docker-compose.yml
        main_service: Name of the main service
        project_name: Docker Compose project name

    Returns:
        Function that returns DockerComposeRuntimeConfig

    Example:
        >>> runtime_fn = compose_runtime(
        ...     compose_file="docker-compose.yml",
        ...     main_service="web"
        ... )
    """
    def _runtime(task: Task) -> DockerComposeRuntimeConfig:
        return DockerComposeRuntimeConfig(
            compose_file=compose_file,
            main_service=main_service,
            project_name=project_name
        )
    return _runtime


def dynamic_compose_runtime(
    services_fn: Callable[[Task], Dict[str, ServiceConfig]],
    main_service: str = "main"
) -> Callable[[Task], DockerComposeRuntimeConfig]:
    """
    Create a dynamic Docker Compose runtime.

    Args:
        services_fn: Function that creates service configs based on task
        main_service: Name of the main service

    Returns:
        Function that returns DockerComposeRuntimeConfig based on task

    Example:
        >>> def create_services(task):
        ...     return {
        ...         "app": ServiceConfig(image=f"myapp:{task.metadata['version']}"),
        ...         "db": ServiceConfig(image="postgres:13")
        ...     }
        >>> runtime_fn = dynamic_compose_runtime(create_services, main_service="app")
    """
    def _runtime(task: Task) -> DockerComposeRuntimeConfig:
        services = services_fn(task)
        return DockerComposeRuntimeConfig(
            services=services,
            main_service=main_service
        )
    return _runtime


# ============================================================================
# Scoring Shortcuts
# ============================================================================

def binary_score(trajectory) -> float:
    """
    Binary scoring: 1.0 if final step has positive reward, else 0.0.

    Args:
        trajectory: Trajectory to score

    Returns:
        1.0 or 0.0
    """
    if not trajectory.steps:
        return 0.0
    return 1.0 if trajectory.steps[-1].reward > 0 else 0.0


def sum_rewards(trajectory) -> float:
    """
    Sum of all rewards in trajectory.

    Args:
        trajectory: Trajectory to score

    Returns:
        Total reward
    """
    return sum(step.reward for step in trajectory.steps)


def average_reward(trajectory) -> float:
    """
    Average reward per step.

    Args:
        trajectory: Trajectory to score

    Returns:
        Average reward
    """
    if not trajectory.steps:
        return 0.0
    return sum(step.reward for step in trajectory.steps) / len(trajectory.steps)


def discounted_return(trajectory, gamma: float = 0.99) -> float:
    """
    Discounted return with discount factor gamma.

    Args:
        trajectory: Trajectory to score
        gamma: Discount factor

    Returns:
        Discounted return
    """
    return sum(
        gamma ** i * step.reward
        for i, step in enumerate(trajectory.steps)
    )
