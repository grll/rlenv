"""Runtime mixins for different execution environments."""

from typing import Dict, Optional
from ..types import Task, RuntimeConfig, DockerRuntimeConfig, DockerComposeRuntimeConfig


class DockerRuntimeMixin:
    """Mixin for simple Docker container runtime."""

    docker_image: str = "python:3.11"
    docker_memory: str = "4g"
    docker_cpu: float = 2.0
    docker_network_mode: str = "bridge"
    docker_timeout: int = 300
    docker_volumes: Dict[str, str] = {}
    docker_ports: Dict[int, int] = {}
    docker_env_vars: Dict[str, str] = {}

    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Get Docker runtime configuration."""
        return DockerRuntimeConfig(
            image=self.docker_image,
            memory_limit=self.docker_memory,
            cpu_limit=self.docker_cpu,
            network_mode=self.docker_network_mode,
            timeout=self.docker_timeout,
            volumes=self.docker_volumes.copy() if self.docker_volumes else {},
            ports=self.docker_ports.copy() if self.docker_ports else {},
            environment_vars=self.docker_env_vars.copy() if self.docker_env_vars else {},
        )


class DynamicDockerRuntimeMixin:
    """Mixin for task-dependent Docker runtime."""

    image_mapping: Dict[str, str] = {}  # Override in subclass
    default_image: str = "python:3.11"
    runtime_key_field: str = "runtime_key"
    docker_memory: str = "4g"
    docker_cpu: float = 2.0
    docker_timeout: int = 300

    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Get task-specific Docker runtime configuration."""
        key = task.metadata.get(self.runtime_key_field, "default")
        image = self.image_mapping.get(key, self.default_image)

        # Allow per-task resource overrides
        memory = task.metadata.get("memory_limit", self.docker_memory)
        cpu = task.metadata.get("cpu_limit", self.docker_cpu)
        timeout = task.metadata.get("timeout", self.docker_timeout)

        return DockerRuntimeConfig(
            image=image,
            memory_limit=memory,
            cpu_limit=cpu,
            timeout=timeout,
        )


class ComposeRuntimeMixin:
    """Mixin for Docker Compose runtime."""

    compose_file: str = None
    main_service: str = "app"
    compose_services: list = []
    compose_project_name: Optional[str] = None
    compose_timeout: int = 300
    compose_env_vars: Dict[str, str] = {}

    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Get Docker Compose runtime configuration."""
        if not self.compose_file:
            raise ValueError("compose_file must be set when using ComposeRuntimeMixin")

        return DockerComposeRuntimeConfig(
            compose_file=self.compose_file,
            main_service=self.main_service,
            services=self.compose_services.copy() if self.compose_services else [],
            project_name=self.compose_project_name,
            timeout=self.compose_timeout,
            environment_vars=self.compose_env_vars.copy() if self.compose_env_vars else {},
        )


class DynamicComposeRuntimeMixin:
    """Mixin for task-dependent Compose runtime."""

    compose_mapping: Dict[str, str] = {}  # key -> compose_file path
    compose_key_field: str = "compose_key"
    main_service: str = "app"
    compose_timeout: int = 300

    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Get task-specific Compose runtime configuration."""
        if not self.compose_mapping:
            raise ValueError("compose_mapping must be set when using DynamicComposeRuntimeMixin")

        compose_key = task.metadata.get(self.compose_key_field)
        compose_file = self.compose_mapping.get(
            compose_key,
            list(self.compose_mapping.values())[0]  # Default to first mapping
        )

        # Allow per-task overrides
        main_service = task.metadata.get("main_service", self.main_service)
        timeout = task.metadata.get("timeout", self.compose_timeout)

        return DockerComposeRuntimeConfig(
            compose_file=compose_file,
            main_service=main_service,
            timeout=timeout,
        )


class ResourceScalingMixin:
    """Mixin for dynamic resource scaling based on task complexity."""

    base_memory: str = "2g"
    base_cpu: float = 1.0
    memory_scale_factor: float = 1.0
    cpu_scale_factor: float = 1.0

    def get_scaled_resources(self, task: Task) -> tuple[str, float]:
        """
        Calculate scaled resources based on task metadata.

        Task metadata can include:
        - complexity: int (0-10)
        - estimated_runtime: float (seconds)
        """
        complexity = task.metadata.get("complexity", 5)
        scale = 1.0 + (complexity / 10.0)

        # Parse base memory (e.g., "2g" -> 2.0)
        base_mem_value = float(self.base_memory.rstrip('gGmMkK'))
        base_mem_unit = self.base_memory[-1].lower()

        scaled_mem_value = base_mem_value * scale * self.memory_scale_factor
        scaled_memory = f"{scaled_mem_value:.1f}{base_mem_unit}"

        scaled_cpu = self.base_cpu * scale * self.cpu_scale_factor

        return scaled_memory, scaled_cpu


class HybridRuntimeMixin:
    """
    Mixin that selects between Docker and Compose based on task requirements.

    Useful for environments where some tasks need simple containers
    and others need full service stacks.
    """

    docker_image: str = "python:3.11"
    compose_file: str = None
    main_service: str = "app"
    complexity_threshold: int = 7  # Use compose if complexity >= threshold

    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Select runtime based on task complexity."""
        complexity = task.metadata.get("complexity", 0)
        needs_services = task.metadata.get("needs_services", False)

        if needs_services or complexity >= self.complexity_threshold:
            # Use Docker Compose for complex tasks
            if not self.compose_file:
                raise ValueError("compose_file must be set for complex tasks")
            return DockerComposeRuntimeConfig(
                compose_file=self.compose_file,
                main_service=self.main_service,
            )
        else:
            # Use simple Docker for simple tasks
            return DockerRuntimeConfig(
                image=self.docker_image,
            )
