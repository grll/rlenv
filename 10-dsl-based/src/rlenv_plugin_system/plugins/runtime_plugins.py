"""Built-in runtime plugins for different execution environments."""

import logging
from typing import Callable, Optional
from ..plugin import RuntimePlugin, PluginRegistry
from ..types import (
    Task,
    RuntimeConfig,
    DockerRuntimeConfig,
    ComposeRuntimeConfig,
    ProcessRuntimeConfig,
    RuntimeType
)

logger = logging.getLogger(__name__)


@PluginRegistry.register("docker")
class DockerPlugin(RuntimePlugin):
    """Plugin for Docker-based runtime environments.

    Example:
        env.use(DockerPlugin("python:3.11", ports={"8080": 8080}))
    """

    def __init__(
        self,
        image: str,
        command: Optional[list[str]] = None,
        volumes: Optional[dict] = None,
        ports: Optional[dict] = None,
        env_vars: Optional[dict] = None,
        network_mode: Optional[str] = None,
        working_dir: Optional[str] = None,
        timeout: float = 300.0
    ):
        """Initialize Docker plugin.

        Args:
            image: Docker image to use
            command: Command to run in container
            volumes: Volume mappings
            ports: Port mappings
            env_vars: Environment variables
            network_mode: Network mode
            working_dir: Working directory in container
            timeout: Runtime timeout in seconds
        """
        self.image = image
        self.command = command
        self.volumes = volumes or {}
        self.ports = ports or {}
        self.env_vars = env_vars or {}
        self.network_mode = network_mode
        self.working_dir = working_dir
        self.timeout = timeout

    def setup(self, env) -> None:
        """Setup plugin."""
        logger.info(f"Configured Docker runtime with image: {self.image}")

    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Get Docker runtime configuration.

        Args:
            task: Task to get runtime for

        Returns:
            DockerRuntimeConfig
        """
        # Merge task environment variables with plugin env vars
        merged_env_vars = {**self.env_vars}
        if "env_vars" in task.metadata:
            merged_env_vars.update(task.metadata["env_vars"])

        return DockerRuntimeConfig(
            image=self.image,
            command=self.command,
            volumes=self.volumes,
            ports=self.ports,
            env_vars=merged_env_vars,
            network_mode=self.network_mode,
            working_dir=self.working_dir,
            timeout=task.timeout or self.timeout
        )


@PluginRegistry.register("dynamic_docker")
class DynamicDockerPlugin(RuntimePlugin):
    """Plugin for dynamically selecting Docker images based on task.

    Example:
        def get_image(task):
            return f"{task.metadata['language']}:latest"

        env.use(DynamicDockerPlugin(get_image))
    """

    def __init__(
        self,
        image_fn: Callable[[Task], str],
        command_fn: Optional[Callable[[Task], list[str]]] = None,
        volumes: Optional[dict] = None,
        ports: Optional[dict] = None,
        env_vars: Optional[dict] = None,
        timeout: float = 300.0
    ):
        """Initialize dynamic Docker plugin.

        Args:
            image_fn: Function that takes Task and returns image name
            command_fn: Function that takes Task and returns command
            volumes: Volume mappings
            ports: Port mappings
            env_vars: Environment variables
            timeout: Runtime timeout in seconds
        """
        self.image_fn = image_fn
        self.command_fn = command_fn
        self.volumes = volumes or {}
        self.ports = ports or {}
        self.env_vars = env_vars or {}
        self.timeout = timeout

    def setup(self, env) -> None:
        """Setup plugin."""
        logger.info("Configured dynamic Docker runtime")

    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Get Docker runtime configuration.

        Args:
            task: Task to get runtime for

        Returns:
            DockerRuntimeConfig
        """
        image = self.image_fn(task)
        command = self.command_fn(task) if self.command_fn else None

        merged_env_vars = {**self.env_vars}
        if "env_vars" in task.metadata:
            merged_env_vars.update(task.metadata["env_vars"])

        return DockerRuntimeConfig(
            image=image,
            command=command,
            volumes=self.volumes,
            ports=self.ports,
            env_vars=merged_env_vars,
            timeout=task.timeout or self.timeout
        )


@PluginRegistry.register("compose")
class ComposePlugin(RuntimePlugin):
    """Plugin for Docker Compose runtime environments.

    Example:
        env.use(ComposePlugin("docker-compose.yml", service_name="app"))
    """

    def __init__(
        self,
        compose_file: str = "docker-compose.yml",
        service_name: str = "app",
        project_name: Optional[str] = None,
        env_vars: Optional[dict] = None,
        timeout: float = 300.0
    ):
        """Initialize Compose plugin.

        Args:
            compose_file: Path to docker-compose.yml
            service_name: Name of service to connect to
            project_name: Compose project name
            env_vars: Environment variables
            timeout: Runtime timeout in seconds
        """
        self.compose_file = compose_file
        self.service_name = service_name
        self.project_name = project_name
        self.env_vars = env_vars or {}
        self.timeout = timeout

    def setup(self, env) -> None:
        """Setup plugin."""
        logger.info(f"Configured Compose runtime with file: {self.compose_file}")

    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Get Compose runtime configuration.

        Args:
            task: Task to get runtime for

        Returns:
            ComposeRuntimeConfig
        """
        merged_env_vars = {**self.env_vars}
        if "env_vars" in task.metadata:
            merged_env_vars.update(task.metadata["env_vars"])

        return ComposeRuntimeConfig(
            compose_file=self.compose_file,
            service_name=self.service_name,
            project_name=self.project_name,
            env_vars=merged_env_vars,
            timeout=task.timeout or self.timeout
        )


@PluginRegistry.register("process")
class ProcessPlugin(RuntimePlugin):
    """Plugin for local process runtime environments.

    Example:
        env.use(ProcessPlugin(["python", "-m", "http.server", "8000"]))
    """

    def __init__(
        self,
        command: list[str],
        cwd: Optional[str] = None,
        env_vars: Optional[dict] = None,
        shell: bool = False,
        timeout: float = 300.0
    ):
        """Initialize Process plugin.

        Args:
            command: Command to execute
            cwd: Working directory
            env_vars: Environment variables
            shell: Whether to use shell
            timeout: Runtime timeout in seconds
        """
        self.command = command
        self.cwd = cwd
        self.env_vars = env_vars or {}
        self.shell = shell
        self.timeout = timeout

    def setup(self, env) -> None:
        """Setup plugin."""
        logger.info(f"Configured process runtime: {' '.join(self.command)}")

    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Get Process runtime configuration.

        Args:
            task: Task to get runtime for

        Returns:
            ProcessRuntimeConfig
        """
        merged_env_vars = {**self.env_vars}
        if "env_vars" in task.metadata:
            merged_env_vars.update(task.metadata["env_vars"])

        return ProcessRuntimeConfig(
            command=self.command,
            cwd=self.cwd,
            env_vars=merged_env_vars,
            shell=self.shell,
            timeout=task.timeout or self.timeout
        )


@PluginRegistry.register("mock")
class MockPlugin(RuntimePlugin):
    """Plugin for mock runtime (testing only).

    Example:
        env.use(MockPlugin())
    """

    def __init__(self):
        """Initialize Mock plugin."""
        pass

    def setup(self, env) -> None:
        """Setup plugin."""
        logger.info("Configured mock runtime")

    def get_runtime(self, task: Task) -> RuntimeConfig:
        """Get mock runtime configuration.

        Args:
            task: Task to get runtime for

        Returns:
            RuntimeConfig with MOCK type
        """
        return RuntimeConfig(
            runtime_type=RuntimeType.MOCK,
            timeout=task.timeout or 300.0
        )
