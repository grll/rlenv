"""Runtime management for Docker, Docker Compose, and Local execution.

This module handles the creation, management, and cleanup of runtime environments.
"""

import subprocess
import json
import tempfile
import os
from pathlib import Path
from typing import Any
import logging

from .types import (
    RuntimeConfig,
    RuntimeContext,
    DockerRuntimeConfig,
    DockerComposeRuntimeConfig,
    LocalRuntimeConfig,
    RuntimeType,
)

logger = logging.getLogger(__name__)


class RuntimeError(Exception):
    """Raised when runtime operations fail."""
    pass


class RuntimeManager:
    """Manages runtime environments for RL tasks.

    Handles creation and cleanup of Docker containers, Docker Compose stacks,
    and local execution environments.
    """

    def __init__(self):
        """Initialize the RuntimeManager."""
        self._active_runtimes: dict[str, RuntimeContext] = {}

    def create_runtime(self, config: RuntimeConfig, task_id: str) -> RuntimeContext:
        """Create a runtime environment based on the configuration.

        Args:
            config: Runtime configuration
            task_id: Unique ID for this task instance

        Returns:
            RuntimeContext for the created runtime

        Raises:
            RuntimeError: If runtime creation fails
        """
        if config.runtime_type == RuntimeType.DOCKER:
            return self._create_docker_runtime(config, task_id)
        elif config.runtime_type == RuntimeType.DOCKER_COMPOSE:
            return self._create_docker_compose_runtime(config, task_id)
        elif config.runtime_type == RuntimeType.LOCAL:
            return self._create_local_runtime(config, task_id)
        else:
            raise RuntimeError(f"Unknown runtime type: {config.runtime_type}")

    def _create_docker_runtime(
        self, config: DockerRuntimeConfig, task_id: str
    ) -> RuntimeContext:
        """Create a Docker container runtime.

        Args:
            config: Docker runtime configuration
            task_id: Unique ID for this task

        Returns:
            RuntimeContext with container information
        """
        try:
            # Build docker run command
            cmd = ["docker", "run", "-d", "--name", f"rlenv_{task_id}"]

            # Add port mappings
            for host_port, container_port in config.ports.items():
                cmd.extend(["-p", f"{host_port}:{container_port}"])

            # Add environment variables
            for key, value in config.environment.items():
                cmd.extend(["-e", f"{key}={value}"])

            # Add volume mounts
            for host_path, container_path in config.volumes.items():
                cmd.extend(["-v", f"{host_path}:{container_path}"])

            # Add image
            cmd.append(config.image)

            # Add command if specified
            if config.command:
                cmd.extend(config.command.split())

            # Run container
            result = subprocess.run(
                cmd, capture_output=True, text=True, check=True
            )
            container_id = result.stdout.strip()

            logger.info(f"Created Docker container: {container_id}")

            context = RuntimeContext(
                config=config,
                container_id=container_id,
                metadata={"task_id": task_id},
            )
            self._active_runtimes[task_id] = context
            return context

        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"Failed to create Docker container: {e.stderr}"
            ) from e

    def _create_docker_compose_runtime(
        self, config: DockerComposeRuntimeConfig, task_id: str
    ) -> RuntimeContext:
        """Create a Docker Compose runtime.

        Args:
            config: Docker Compose runtime configuration
            task_id: Unique ID for this task

        Returns:
            RuntimeContext with compose information
        """
        try:
            # Create temporary directory for compose file
            temp_dir = tempfile.mkdtemp(prefix=f"rlenv_{task_id}_")
            compose_file = Path(temp_dir) / "docker-compose.yml"

            # Build compose configuration
            compose_config = {
                "version": "3.8",
                "services": {},
            }

            for service_name, service_config in config.services.items():
                service_def = {
                    "image": service_config.image,
                    "container_name": f"rlenv_{task_id}_{service_name}",
                }

                if service_config.ports:
                    service_def["ports"] = [
                        f"{host}:{container}"
                        for host, container in service_config.ports.items()
                    ]

                if service_config.environment:
                    service_def["environment"] = service_config.environment

                if service_config.volumes:
                    service_def["volumes"] = [
                        f"{host}:{container}"
                        for host, container in service_config.volumes.items()
                    ]

                if service_config.command:
                    service_def["command"] = service_config.command

                compose_config["services"][service_name] = service_def

            if config.networks:
                compose_config["networks"] = config.networks

            # Write compose file
            import yaml
            with open(compose_file, "w") as f:
                yaml.dump(compose_config, f)

            # Start compose stack
            subprocess.run(
                ["docker-compose", "-f", str(compose_file), "-p", f"rlenv_{task_id}", "up", "-d"],
                capture_output=True,
                text=True,
                check=True,
            )

            # Get container IDs
            result = subprocess.run(
                ["docker-compose", "-f", str(compose_file), "-p", f"rlenv_{task_id}", "ps", "-q"],
                capture_output=True,
                text=True,
                check=True,
            )
            container_ids = {
                service_name: cid.strip()
                for service_name, cid in zip(
                    config.services.keys(),
                    result.stdout.strip().split("\n")
                )
            }

            logger.info(f"Created Docker Compose stack: {task_id}")

            context = RuntimeContext(
                config=config,
                container_ids=container_ids,
                metadata={
                    "task_id": task_id,
                    "compose_file": str(compose_file),
                    "temp_dir": temp_dir,
                },
            )
            self._active_runtimes[task_id] = context
            return context

        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"Failed to create Docker Compose stack: {e.stderr}"
            ) from e
        except Exception as e:
            raise RuntimeError(
                f"Failed to create Docker Compose stack: {e}"
            ) from e

    def _create_local_runtime(
        self, config: LocalRuntimeConfig, task_id: str
    ) -> RuntimeContext:
        """Create a local runtime environment.

        Args:
            config: Local runtime configuration
            task_id: Unique ID for this task

        Returns:
            RuntimeContext with local execution information
        """
        context = RuntimeContext(
            config=config,
            metadata={
                "task_id": task_id,
                "working_dir": config.working_dir,
            },
        )
        self._active_runtimes[task_id] = context
        logger.info(f"Created local runtime: {task_id}")
        return context

    def execute_command(
        self, runtime: RuntimeContext, command: str, timeout: int = 30
    ) -> tuple[str, str, int]:
        """Execute a command in the runtime environment.

        Args:
            runtime: Runtime context
            command: Command to execute
            timeout: Command timeout in seconds

        Returns:
            Tuple of (stdout, stderr, return_code)

        Raises:
            RuntimeError: If command execution fails
        """
        if runtime.config.runtime_type == RuntimeType.DOCKER:
            return self._execute_docker_command(runtime, command, timeout)
        elif runtime.config.runtime_type == RuntimeType.DOCKER_COMPOSE:
            return self._execute_compose_command(runtime, command, timeout)
        elif runtime.config.runtime_type == RuntimeType.LOCAL:
            return self._execute_local_command(runtime, command, timeout)
        else:
            raise RuntimeError(f"Unknown runtime type: {runtime.config.runtime_type}")

    def _execute_docker_command(
        self, runtime: RuntimeContext, command: str, timeout: int
    ) -> tuple[str, str, int]:
        """Execute command in Docker container."""
        try:
            result = subprocess.run(
                ["docker", "exec", runtime.container_id, "sh", "-c", command],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return result.stdout, result.stderr, result.returncode
        except subprocess.TimeoutExpired:
            return "", f"Command timed out after {timeout}s", 124
        except Exception as e:
            raise RuntimeError(f"Failed to execute command: {e}") from e

    def _execute_compose_command(
        self, runtime: RuntimeContext, command: str, timeout: int
    ) -> tuple[str, str, int]:
        """Execute command in Docker Compose service (uses first service)."""
        try:
            # Execute in the first service
            service_name = list(runtime.container_ids.keys())[0]
            container_id = runtime.container_ids[service_name]

            result = subprocess.run(
                ["docker", "exec", container_id, "sh", "-c", command],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return result.stdout, result.stderr, result.returncode
        except subprocess.TimeoutExpired:
            return "", f"Command timed out after {timeout}s", 124
        except Exception as e:
            raise RuntimeError(f"Failed to execute command: {e}") from e

    def _execute_local_command(
        self, runtime: RuntimeContext, command: str, timeout: int
    ) -> tuple[str, str, int]:
        """Execute command locally."""
        try:
            env = os.environ.copy()
            if isinstance(runtime.config, LocalRuntimeConfig):
                env.update(runtime.config.environment)

            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=runtime.config.working_dir if isinstance(runtime.config, LocalRuntimeConfig) else None,
                env=env,
            )
            return result.stdout, result.stderr, result.returncode
        except subprocess.TimeoutExpired:
            return "", f"Command timed out after {timeout}s", 124
        except Exception as e:
            raise RuntimeError(f"Failed to execute command: {e}") from e

    def cleanup_runtime(self, runtime: RuntimeContext) -> None:
        """Clean up a runtime environment.

        Args:
            runtime: Runtime context to clean up
        """
        task_id = runtime.metadata.get("task_id")

        try:
            if runtime.config.runtime_type == RuntimeType.DOCKER:
                if runtime.container_id:
                    subprocess.run(
                        ["docker", "stop", runtime.container_id],
                        capture_output=True,
                        check=False,
                    )
                    subprocess.run(
                        ["docker", "rm", runtime.container_id],
                        capture_output=True,
                        check=False,
                    )
                    logger.info(f"Cleaned up Docker container: {runtime.container_id}")

            elif runtime.config.runtime_type == RuntimeType.DOCKER_COMPOSE:
                compose_file = runtime.metadata.get("compose_file")
                if compose_file:
                    subprocess.run(
                        ["docker-compose", "-f", compose_file, "-p", f"rlenv_{task_id}", "down", "-v"],
                        capture_output=True,
                        check=False,
                    )
                    # Clean up temp directory
                    temp_dir = runtime.metadata.get("temp_dir")
                    if temp_dir:
                        import shutil
                        shutil.rmtree(temp_dir, ignore_errors=True)
                    logger.info(f"Cleaned up Docker Compose stack: {task_id}")

            elif runtime.config.runtime_type == RuntimeType.LOCAL:
                logger.info(f"Cleaned up local runtime: {task_id}")

        except Exception as e:
            logger.error(f"Error cleaning up runtime: {e}")

        finally:
            if task_id and task_id in self._active_runtimes:
                del self._active_runtimes[task_id]

    def cleanup_all(self) -> None:
        """Clean up all active runtimes."""
        for runtime in list(self._active_runtimes.values()):
            self.cleanup_runtime(runtime)

    def __del__(self):
        """Clean up all runtimes on deletion."""
        try:
            self.cleanup_all()
        except:
            pass
