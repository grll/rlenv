"""Runtime management for Docker and Docker Compose environments."""

import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union
import uuid

from .types import (
    DockerComposeRuntimeConfig,
    DockerRuntimeConfig,
    RuntimeConfig,
    RuntimeContext,
    RuntimeType,
)


class RuntimeManager:
    """Manages Docker and Docker Compose runtimes for RL environments."""

    def __init__(self):
        self._active_runtimes: Dict[str, RuntimeContext] = {}

    def create_runtime(
        self, config: RuntimeConfig, task_id: Optional[str] = None
    ) -> RuntimeContext:
        """
        Create and start a runtime environment.

        Args:
            config: Runtime configuration
            task_id: Optional task ID for naming

        Returns:
            RuntimeContext for interacting with the runtime

        Raises:
            RuntimeError: If runtime creation fails
        """
        if isinstance(config, DockerRuntimeConfig):
            return self._create_docker_runtime(config, task_id)
        elif isinstance(config, DockerComposeRuntimeConfig):
            return self._create_compose_runtime(config, task_id)
        else:
            raise ValueError(f"Unsupported runtime config type: {type(config)}")

    def _create_docker_runtime(
        self, config: DockerRuntimeConfig, task_id: Optional[str] = None
    ) -> RuntimeContext:
        """Create a Docker container runtime."""
        container_name = f"rlenv-{task_id or uuid.uuid4().hex[:8]}"

        # Build docker run command
        cmd = ["docker", "run", "-d", "--name", container_name]

        # Add environment variables
        for key, value in config.environment.items():
            cmd.extend(["-e", f"{key}={value}"])

        # Add volumes
        for host_path, container_path in config.volumes.items():
            cmd.extend(["-v", f"{host_path}:{container_path}"])

        # Add ports
        for host_port, container_port in config.ports.items():
            cmd.extend(["-p", f"{host_port}:{container_port}"])

        # Add working directory
        if config.working_dir:
            cmd.extend(["-w", config.working_dir])

        # Add network mode
        if config.network_mode:
            cmd.extend(["--network", config.network_mode])

        # Add image
        image = f"{config.image}:{config.tag}"
        cmd.append(image)

        # Add command
        if config.command:
            if isinstance(config.command, list):
                cmd.extend(config.command)
            else:
                cmd.extend(["sh", "-c", config.command])
        else:
            # Keep container running
            cmd.extend(["tail", "-f", "/dev/null"])

        # Run the container
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, check=True, timeout=30
            )
            container_id = result.stdout.strip()
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"Failed to create Docker container: {e.stderr}"
            ) from e

        # Wait for container to be ready
        time.sleep(1)

        # Create runtime context
        ctx = RuntimeContext(
            runtime_type=RuntimeType.DOCKER,
            container_id=container_id,
            environment=config.environment.copy(),
            volumes=config.volumes.copy(),
            metadata={"container_name": container_name, "image": image},
        )

        # Bind methods to context
        ctx.exec_command = lambda cmd, workdir=None: self._docker_exec(
            container_id, cmd, workdir
        )
        ctx.read_file = lambda path: self._docker_read_file(container_id, path)
        ctx.write_file = lambda path, content: self._docker_write_file(
            container_id, path, content
        )

        self._active_runtimes[container_id] = ctx
        return ctx

    def _create_compose_runtime(
        self, config: DockerComposeRuntimeConfig, task_id: Optional[str] = None
    ) -> RuntimeContext:
        """Create a Docker Compose runtime."""
        project_name = config.project_name or f"rlenv-{task_id or uuid.uuid4().hex[:8]}"

        # Build docker-compose up command
        cmd = ["docker-compose", "-f", config.compose_file, "-p", project_name]

        # Add environment variables to command
        env = config.environment.copy()
        env.update({"COMPOSE_PROJECT_NAME": project_name})

        # Build or pull images if needed
        if config.build:
            build_cmd = cmd + ["build"]
            try:
                subprocess.run(
                    build_cmd, check=True, capture_output=True, text=True, env=env
                )
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"Failed to build Docker Compose: {e.stderr}") from e

        # Start services
        up_cmd = cmd + ["up", "-d"]
        if config.services:
            up_cmd.extend(config.services)

        try:
            subprocess.run(
                up_cmd, check=True, capture_output=True, text=True, env=env, timeout=60
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to start Docker Compose: {e.stderr}") from e

        # Wait for services to be ready
        time.sleep(2)

        # Get primary service container ID
        container_id = None
        if config.services:
            ps_cmd = cmd + ["ps", "-q", config.services[0]]
            try:
                result = subprocess.run(
                    ps_cmd, check=True, capture_output=True, text=True, env=env
                )
                container_id = result.stdout.strip().split("\n")[0]
            except subprocess.CalledProcessError:
                pass

        # Create runtime context
        ctx = RuntimeContext(
            runtime_type=RuntimeType.DOCKER_COMPOSE,
            container_id=container_id,
            compose_project=project_name,
            environment=config.environment.copy(),
            metadata={
                "compose_file": config.compose_file,
                "services": config.services,
                "project_name": project_name,
            },
        )

        # Bind methods to context
        if container_id:
            ctx.exec_command = lambda cmd, workdir=None: self._docker_exec(
                container_id, cmd, workdir
            )
            ctx.read_file = lambda path: self._docker_read_file(container_id, path)
            ctx.write_file = lambda path, content: self._docker_write_file(
                container_id, path, content
            )
        else:
            ctx.exec_command = lambda cmd, workdir=None: self._compose_exec(
                config.compose_file, project_name, config.services[0] if config.services else "app", cmd, workdir, env
            )

        self._active_runtimes[project_name] = ctx
        return ctx

    def _docker_exec(
        self, container_id: str, command: str, workdir: Optional[str] = None
    ) -> Dict[str, Any]:
        """Execute a command in a Docker container."""
        cmd = ["docker", "exec"]
        if workdir:
            cmd.extend(["-w", workdir])
        cmd.extend([container_id, "sh", "-c", command])

        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=30
            )
            return {
                "output": result.stdout,
                "error": result.stderr,
                "exit_code": result.returncode,
                "success": result.returncode == 0,
            }
        except subprocess.TimeoutExpired:
            return {
                "output": "",
                "error": "Command timed out",
                "exit_code": -1,
                "success": False,
            }

    def _compose_exec(
        self, compose_file: str, project_name: str, service: str, command: str, workdir: Optional[str] = None, env: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """Execute a command in a Docker Compose service."""
        cmd = ["docker-compose", "-f", compose_file, "-p", project_name, "exec", "-T"]
        if workdir:
            cmd.extend(["-w", workdir])
        cmd.extend([service, "sh", "-c", command])

        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=30, env=env
            )
            return {
                "output": result.stdout,
                "error": result.stderr,
                "exit_code": result.returncode,
                "success": result.returncode == 0,
            }
        except subprocess.TimeoutExpired:
            return {
                "output": "",
                "error": "Command timed out",
                "exit_code": -1,
                "success": False,
            }

    def _docker_read_file(self, container_id: str, path: str) -> str:
        """Read a file from a Docker container."""
        cmd = ["docker", "exec", container_id, "cat", path]
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, check=True, timeout=10
            )
            return result.stdout
        except subprocess.CalledProcessError as e:
            raise FileNotFoundError(f"Could not read file {path}: {e.stderr}") from e

    def _docker_write_file(self, container_id: str, path: str, content: str) -> None:
        """Write a file to a Docker container."""
        # Create a temporary file with the content
        with tempfile.NamedTemporaryFile(mode="w", delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        try:
            # Copy file to container
            cmd = ["docker", "cp", tmp_path, f"{container_id}:{path}"]
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=10)
        except subprocess.CalledProcessError as e:
            raise IOError(f"Could not write file {path}: {e.stderr}") from e
        finally:
            # Clean up temp file
            Path(tmp_path).unlink(missing_ok=True)

    def cleanup_runtime(self, ctx: RuntimeContext) -> None:
        """
        Clean up and remove a runtime environment.

        Args:
            ctx: The runtime context to clean up
        """
        try:
            if ctx.runtime_type == RuntimeType.DOCKER and ctx.container_id:
                # Stop and remove container
                subprocess.run(
                    ["docker", "stop", ctx.container_id],
                    capture_output=True,
                    timeout=10,
                )
                subprocess.run(
                    ["docker", "rm", ctx.container_id],
                    capture_output=True,
                    timeout=10,
                )
                self._active_runtimes.pop(ctx.container_id, None)

            elif ctx.runtime_type == RuntimeType.DOCKER_COMPOSE and ctx.compose_project:
                compose_file = ctx.metadata.get("compose_file")
                if compose_file:
                    # Stop and remove compose project
                    cmd = [
                        "docker-compose",
                        "-f",
                        compose_file,
                        "-p",
                        ctx.compose_project,
                        "down",
                        "-v",
                    ]
                    subprocess.run(cmd, capture_output=True, timeout=30)
                self._active_runtimes.pop(ctx.compose_project, None)

        except Exception as e:
            print(f"Warning: Failed to cleanup runtime: {e}")

    def cleanup_all(self) -> None:
        """Clean up all active runtimes."""
        for ctx in list(self._active_runtimes.values()):
            self.cleanup_runtime(ctx)

    def get_active_runtimes(self) -> Dict[str, RuntimeContext]:
        """Get all active runtime contexts."""
        return self._active_runtimes.copy()
