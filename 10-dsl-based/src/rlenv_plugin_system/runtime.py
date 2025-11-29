"""Runtime management for executing tasks in different environments."""

import docker
import subprocess
import time
import logging
from typing import Optional
from .types import (
    RuntimeConfig,
    RuntimeContext,
    DockerRuntimeConfig,
    ComposeRuntimeConfig,
    ProcessRuntimeConfig,
    RuntimeType
)

logger = logging.getLogger(__name__)


class DockerRuntimeContext(RuntimeContext):
    """Runtime context for Docker containers."""

    def __init__(self, config: DockerRuntimeConfig):
        super().__init__(config)
        self.config: DockerRuntimeConfig = config
        self.client: Optional[docker.DockerClient] = None
        self.container: Optional[docker.models.containers.Container] = None

    def start(self) -> None:
        """Start the Docker container."""
        logger.info(f"Starting Docker container with image: {self.config.image}")
        try:
            self.client = docker.from_env()

            # Prepare container configuration
            container_config = {
                "image": self.config.image,
                "detach": True,
                "environment": self.config.env_vars,
                "auto_remove": False,
            }

            if self.config.command:
                container_config["command"] = self.config.command

            if self.config.volumes:
                container_config["volumes"] = self.config.volumes

            if self.config.ports:
                container_config["ports"] = self.config.ports

            if self.config.network_mode:
                container_config["network_mode"] = self.config.network_mode

            if self.config.working_dir:
                container_config["working_dir"] = self.config.working_dir

            # Create and start container
            self.container = self.client.containers.run(**container_config)

            # Wait for container to be ready
            max_wait = 10
            for _ in range(max_wait):
                self.container.reload()
                if self.container.status == "running":
                    break
                time.sleep(0.5)

            logger.info(f"Container started: {self.container.short_id}")
            self.metadata["container_id"] = self.container.id

        except Exception as e:
            logger.error(f"Failed to start Docker container: {e}")
            raise

    def stop(self) -> None:
        """Stop and remove the Docker container."""
        if self.container:
            try:
                logger.info(f"Stopping container: {self.container.short_id}")
                self.container.stop(timeout=5)
                self.container.remove()
                logger.info("Container stopped and removed")
            except Exception as e:
                logger.error(f"Error stopping container: {e}")
            finally:
                self.container = None

        if self.client:
            self.client.close()
            self.client = None

    def execute(self, command: str) -> tuple[str, str, int]:
        """Execute a command in the container.

        Args:
            command: Command to execute

        Returns:
            (stdout, stderr, return_code)
        """
        if not self.container:
            raise RuntimeError("Container not started")

        try:
            result = self.container.exec_run(
                cmd=["sh", "-c", command],
                demux=True
            )

            stdout = result.output[0].decode() if result.output[0] else ""
            stderr = result.output[1].decode() if result.output[1] else ""
            return_code = result.exit_code

            return stdout, stderr, return_code

        except Exception as e:
            logger.error(f"Error executing command: {e}")
            return "", str(e), -1

    def is_ready(self) -> bool:
        """Check if the container is ready."""
        if not self.container:
            return False

        try:
            self.container.reload()
            return self.container.status == "running"
        except Exception:
            return False


class ComposeRuntimeContext(RuntimeContext):
    """Runtime context for Docker Compose services."""

    def __init__(self, config: ComposeRuntimeConfig):
        super().__init__(config)
        self.config: ComposeRuntimeConfig = config
        self.project_name = config.project_name or f"rlenv_{int(time.time())}"
        self.client: Optional[docker.DockerClient] = None
        self.container: Optional[docker.models.containers.Container] = None

    def start(self) -> None:
        """Start Docker Compose services."""
        logger.info(f"Starting Docker Compose project: {self.project_name}")
        try:
            # Start compose services
            cmd = [
                "docker-compose",
                "-f", self.config.compose_file,
                "-p", self.project_name,
                "up", "-d"
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config.timeout
            )

            if result.returncode != 0:
                raise RuntimeError(f"Failed to start compose: {result.stderr}")

            # Get the container for the service
            self.client = docker.from_env()
            container_name = f"{self.project_name}_{self.config.service_name}_1"

            # Try different naming patterns
            for pattern in [
                f"{self.project_name}_{self.config.service_name}_1",
                f"{self.project_name}-{self.config.service_name}-1",
            ]:
                try:
                    self.container = self.client.containers.get(pattern)
                    break
                except docker.errors.NotFound:
                    continue

            if not self.container:
                # Fall back to listing containers
                containers = self.client.containers.list(
                    filters={"label": f"com.docker.compose.project={self.project_name}"}
                )
                if containers:
                    self.container = containers[0]

            if not self.container:
                raise RuntimeError(f"Could not find container for service {self.config.service_name}")

            logger.info(f"Compose project started: {self.project_name}")
            self.metadata["project_name"] = self.project_name
            self.metadata["container_id"] = self.container.id

        except Exception as e:
            logger.error(f"Failed to start Docker Compose: {e}")
            raise

    def stop(self) -> None:
        """Stop Docker Compose services."""
        try:
            logger.info(f"Stopping Docker Compose project: {self.project_name}")
            cmd = [
                "docker-compose",
                "-f", self.config.compose_file,
                "-p", self.project_name,
                "down", "-v"
            ]

            subprocess.run(cmd, capture_output=True, timeout=30)
            logger.info("Compose project stopped")

        except Exception as e:
            logger.error(f"Error stopping compose: {e}")
        finally:
            self.container = None
            if self.client:
                self.client.close()
                self.client = None

    def execute(self, command: str) -> tuple[str, str, int]:
        """Execute a command in the compose service.

        Args:
            command: Command to execute

        Returns:
            (stdout, stderr, return_code)
        """
        if not self.container:
            raise RuntimeError("Compose service not started")

        try:
            result = self.container.exec_run(
                cmd=["sh", "-c", command],
                demux=True
            )

            stdout = result.output[0].decode() if result.output[0] else ""
            stderr = result.output[1].decode() if result.output[1] else ""
            return_code = result.exit_code

            return stdout, stderr, return_code

        except Exception as e:
            logger.error(f"Error executing command: {e}")
            return "", str(e), -1

    def is_ready(self) -> bool:
        """Check if the compose service is ready."""
        if not self.container:
            return False

        try:
            self.container.reload()
            return self.container.status == "running"
        except Exception:
            return False


class ProcessRuntimeContext(RuntimeContext):
    """Runtime context for local processes."""

    def __init__(self, config: ProcessRuntimeConfig):
        super().__init__(config)
        self.config: ProcessRuntimeConfig = config
        self.process: Optional[subprocess.Popen] = None

    def start(self) -> None:
        """Start the local process."""
        logger.info(f"Starting process: {self.config.command}")
        try:
            self.process = subprocess.Popen(
                self.config.command,
                cwd=self.config.cwd,
                env=self.config.env_vars or None,
                shell=self.config.shell,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            logger.info(f"Process started with PID: {self.process.pid}")
            self.metadata["pid"] = self.process.pid

        except Exception as e:
            logger.error(f"Failed to start process: {e}")
            raise

    def stop(self) -> None:
        """Stop the local process."""
        if self.process:
            try:
                logger.info(f"Stopping process: {self.process.pid}")
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
                logger.info("Process stopped")
            except Exception as e:
                logger.error(f"Error stopping process: {e}")
            finally:
                self.process = None

    def execute(self, command: str) -> tuple[str, str, int]:
        """Execute a command in the process.

        Note: This creates a new subprocess, not using the persistent process.

        Args:
            command: Command to execute

        Returns:
            (stdout, stderr, return_code)
        """
        try:
            result = subprocess.run(
                command,
                cwd=self.config.cwd,
                env=self.config.env_vars or None,
                shell=True,
                capture_output=True,
                text=True,
                timeout=self.config.timeout
            )

            return result.stdout, result.stderr, result.returncode

        except subprocess.TimeoutExpired as e:
            return "", f"Command timed out after {self.config.timeout}s", -1
        except Exception as e:
            logger.error(f"Error executing command: {e}")
            return "", str(e), -1

    def is_ready(self) -> bool:
        """Check if the process is ready."""
        if not self.process:
            return False
        return self.process.poll() is None


class MockRuntimeContext(RuntimeContext):
    """Mock runtime context for testing."""

    def __init__(self, config: RuntimeConfig):
        super().__init__(config)
        self.started = False
        self.execution_log: list[str] = []

    def start(self) -> None:
        """Mock start."""
        logger.info("Starting mock runtime")
        self.started = True

    def stop(self) -> None:
        """Mock stop."""
        logger.info("Stopping mock runtime")
        self.started = False

    def execute(self, command: str) -> tuple[str, str, int]:
        """Mock execute."""
        self.execution_log.append(command)
        return f"Mock output for: {command}", "", 0

    def is_ready(self) -> bool:
        """Mock ready check."""
        return self.started


class RuntimeManager:
    """Manager for creating and managing runtime contexts."""

    @staticmethod
    def create_runtime(config: RuntimeConfig) -> RuntimeContext:
        """Create a runtime context from configuration.

        Args:
            config: Runtime configuration

        Returns:
            RuntimeContext instance

        Raises:
            ValueError: If runtime type is not supported
        """
        if config.runtime_type == RuntimeType.DOCKER:
            return DockerRuntimeContext(config)
        elif config.runtime_type == RuntimeType.DOCKER_COMPOSE:
            return ComposeRuntimeContext(config)
        elif config.runtime_type == RuntimeType.PROCESS:
            return ProcessRuntimeContext(config)
        elif config.runtime_type == RuntimeType.MOCK:
            return MockRuntimeContext(config)
        else:
            raise ValueError(f"Unsupported runtime type: {config.runtime_type}")
