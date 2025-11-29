"""Runtime manager for handling Docker and local process lifecycles."""

import asyncio
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict

import docker
import requests
import yaml

from .types import (
    RuntimeConfig,
    RuntimeContext,
    DockerRuntimeConfig,
    DockerComposeRuntimeConfig,
    LocalRuntimeConfig,
)

logger = logging.getLogger(__name__)


class RuntimeManager:
    """Manages runtime environments for tasks.

    Supports Docker, Docker Compose, and local process runtimes.
    Handles lifecycle management, health checking, and cleanup.
    """

    def __init__(self):
        """Initialize the runtime manager."""
        self.docker_client = docker.from_env()
        self.active_runtimes: Dict[str, RuntimeContext] = {}
        self.active_processes: Dict[str, subprocess.Popen] = {}
        self.compose_projects: Dict[str, Path] = {}

    def start_runtime(self, task_id: str, config: RuntimeConfig) -> RuntimeContext:
        """Start a runtime environment for a task.

        Args:
            task_id: Unique identifier for the task
            config: Runtime configuration

        Returns:
            RuntimeContext with connection information

        Raises:
            RuntimeError: If runtime fails to start or health check fails
        """
        logger.info(f"Starting runtime for task {task_id} with type {config.get_type()}")

        # Stop existing runtime if any
        if task_id in self.active_runtimes:
            logger.warning(f"Stopping existing runtime for task {task_id}")
            self.stop_runtime(task_id)

        if isinstance(config, DockerRuntimeConfig):
            runtime_ctx = self._start_docker_runtime(task_id, config)
        elif isinstance(config, DockerComposeRuntimeConfig):
            runtime_ctx = self._start_compose_runtime(task_id, config)
        elif isinstance(config, LocalRuntimeConfig):
            runtime_ctx = self._start_local_runtime(task_id, config)
        else:
            raise ValueError(f"Unsupported runtime config type: {type(config)}")

        self.active_runtimes[task_id] = runtime_ctx
        logger.info(f"Runtime started successfully for task {task_id}")
        return runtime_ctx

    def stop_runtime(self, task_id: str) -> None:
        """Stop a running runtime environment.

        Args:
            task_id: Unique identifier for the task
        """
        if task_id not in self.active_runtimes:
            logger.warning(f"No active runtime found for task {task_id}")
            return

        runtime_ctx = self.active_runtimes[task_id]
        logger.info(f"Stopping runtime for task {task_id} (type: {runtime_ctx.runtime_type})")

        try:
            if runtime_ctx.runtime_type == "docker":
                self._stop_docker_runtime(task_id, runtime_ctx)
            elif runtime_ctx.runtime_type == "docker-compose":
                self._stop_compose_runtime(task_id, runtime_ctx)
            elif runtime_ctx.runtime_type == "local":
                self._stop_local_runtime(task_id, runtime_ctx)

            del self.active_runtimes[task_id]
            logger.info(f"Runtime stopped successfully for task {task_id}")
        except Exception as e:
            logger.error(f"Error stopping runtime for task {task_id}: {e}")
            raise

    def cleanup_all(self) -> None:
        """Stop all active runtimes."""
        logger.info(f"Cleaning up {len(self.active_runtimes)} active runtimes")
        task_ids = list(self.active_runtimes.keys())
        for task_id in task_ids:
            try:
                self.stop_runtime(task_id)
            except Exception as e:
                logger.error(f"Error cleaning up runtime {task_id}: {e}")

    def _start_docker_runtime(
        self, task_id: str, config: DockerRuntimeConfig
    ) -> RuntimeContext:
        """Start a Docker container runtime."""
        container_name = f"rlenv-{task_id}"

        # Prepare port bindings
        port_bindings = {}
        if config.ports:
            port_bindings = {f"{k}/tcp": k for k in config.ports.keys()}

        # Start container
        try:
            container = self.docker_client.containers.run(
                config.image,
                command=config.command,
                name=container_name,
                environment=config.environment,
                ports=port_bindings,
                volumes=config.volumes,
                network_mode=config.network_mode,
                working_dir=config.working_dir,
                detach=True,
                remove=False,
                auto_remove=False,
            )
        except docker.errors.APIError as e:
            raise RuntimeError(f"Failed to start Docker container: {e}")

        # Wait for container to be ready
        time.sleep(2)  # Give container time to start

        # Get assigned ports
        container.reload()
        ports = {}
        main_url = None

        if config.ports:
            for container_port, host_port in config.ports.items():
                port_info = container.attrs["NetworkSettings"]["Ports"].get(
                    f"{container_port}/tcp"
                )
                if port_info:
                    actual_host_port = int(port_info[0]["HostPort"])
                    ports[container_port] = actual_host_port

                    # Set main_url to first HTTP port
                    if main_url is None:
                        main_url = f"http://localhost:{actual_host_port}"

        runtime_ctx = RuntimeContext(
            task_id=task_id,
            runtime_type="docker",
            container_id=container.id,
            main_url=main_url,
            ports=ports,
            metadata={"container_name": container_name, "image": config.image},
        )

        # Health check if URL is available
        if main_url and config.health_check_path:
            health_url = f"{main_url}{config.health_check_path}"
            self._wait_for_health(health_url, config.health_check_timeout)

        return runtime_ctx

    def _start_compose_runtime(
        self, task_id: str, config: DockerComposeRuntimeConfig
    ) -> RuntimeContext:
        """Start a Docker Compose runtime."""
        # Create temporary directory for compose file
        temp_dir = Path(tempfile.mkdtemp(prefix=f"rlenv-compose-{task_id}-"))
        compose_file = temp_dir / "docker-compose.yml"

        # Write compose file
        compose_file.write_text(config.compose_file_content)

        project_name = f"{config.project_name_prefix}-{task_id}"

        # Start compose services
        env = os.environ.copy()
        env.update(config.environment)

        try:
            subprocess.run(
                ["docker", "compose", "-f", str(compose_file), "-p", project_name, "up", "-d"],
                check=True,
                env=env,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to start Docker Compose: {e.stderr}")

        # Get service container info
        try:
            result = subprocess.run(
                ["docker", "compose", "-f", str(compose_file), "-p", project_name, "ps", "--format", "json"],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )

            # Parse container info
            import json
            containers = [json.loads(line) for line in result.stdout.strip().split("\n") if line]

            # Find the main service container
            main_container = None
            for container in containers:
                if container.get("Service") == config.service_name:
                    main_container = container
                    break

            if not main_container:
                raise RuntimeError(f"Service {config.service_name} not found in compose project")

            container_id = main_container["ID"]

            # Get container details for ports
            container = self.docker_client.containers.get(container_id)
            ports = {}
            main_url = None

            # Extract port mappings
            port_bindings = container.attrs["NetworkSettings"]["Ports"]
            if port_bindings:
                for container_port_str, host_info in port_bindings.items():
                    if host_info:
                        container_port = int(container_port_str.split("/")[0])
                        host_port = int(host_info[0]["HostPort"])
                        ports[container_port] = host_port

                        if main_url is None:
                            main_url = f"http://localhost:{host_port}"

        except (subprocess.CalledProcessError, json.JSONDecodeError) as e:
            # Cleanup on failure
            subprocess.run(
                ["docker", "compose", "-f", str(compose_file), "-p", project_name, "down"],
                capture_output=True,
            )
            raise RuntimeError(f"Failed to get compose service info: {e}")

        self.compose_projects[task_id] = temp_dir

        runtime_ctx = RuntimeContext(
            task_id=task_id,
            runtime_type="docker-compose",
            container_id=container_id,
            main_url=main_url,
            ports=ports,
            metadata={
                "project_name": project_name,
                "service_name": config.service_name,
                "compose_file": str(compose_file),
            },
        )

        # Health check if URL is available
        if main_url and config.health_check_path:
            health_url = f"{main_url}{config.health_check_path}"
            self._wait_for_health(health_url, config.health_check_timeout)

        return runtime_ctx

    def _start_local_runtime(
        self, task_id: str, config: LocalRuntimeConfig
    ) -> RuntimeContext:
        """Start a local process runtime."""
        env = os.environ.copy()
        env.update(config.environment)

        try:
            process = subprocess.Popen(
                config.command,
                env=env,
                cwd=config.working_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to start local process: {e}")

        self.active_processes[task_id] = process

        # Wait a bit for process to start
        time.sleep(1)

        # Check if process is still running
        if process.poll() is not None:
            stdout, stderr = process.communicate()
            raise RuntimeError(
                f"Local process exited immediately. stdout: {stdout}, stderr: {stderr}"
            )

        runtime_ctx = RuntimeContext(
            task_id=task_id,
            runtime_type="local",
            process_id=process.pid,
            main_url=config.health_check_url,
            metadata={"command": " ".join(config.command)},
        )

        # Health check if URL is provided
        if config.health_check_url:
            self._wait_for_health(config.health_check_url, config.health_check_timeout)

        return runtime_ctx

    def _stop_docker_runtime(self, task_id: str, runtime_ctx: RuntimeContext) -> None:
        """Stop a Docker container runtime."""
        try:
            container = self.docker_client.containers.get(runtime_ctx.container_id)
            container.stop(timeout=10)
            container.remove()
        except docker.errors.NotFound:
            logger.warning(f"Container {runtime_ctx.container_id} not found")
        except docker.errors.APIError as e:
            logger.error(f"Error stopping Docker container: {e}")
            raise

    def _stop_compose_runtime(self, task_id: str, runtime_ctx: RuntimeContext) -> None:
        """Stop a Docker Compose runtime."""
        if task_id not in self.compose_projects:
            logger.warning(f"No compose project found for task {task_id}")
            return

        temp_dir = self.compose_projects[task_id]
        compose_file = temp_dir / "docker-compose.yml"
        project_name = runtime_ctx.metadata["project_name"]

        try:
            subprocess.run(
                ["docker", "compose", "-f", str(compose_file), "-p", project_name, "down", "-v"],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except subprocess.CalledProcessError as e:
            logger.error(f"Error stopping compose project: {e.stderr}")
        except subprocess.TimeoutExpired:
            logger.error("Timeout stopping compose project")
        finally:
            # Cleanup temp directory
            try:
                import shutil
                shutil.rmtree(temp_dir)
            except Exception as e:
                logger.warning(f"Failed to cleanup temp directory {temp_dir}: {e}")

            del self.compose_projects[task_id]

    def _stop_local_runtime(self, task_id: str, runtime_ctx: RuntimeContext) -> None:
        """Stop a local process runtime."""
        if task_id not in self.active_processes:
            logger.warning(f"No active process found for task {task_id}")
            return

        process = self.active_processes[task_id]

        try:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                logger.warning(f"Process {process.pid} did not terminate, killing")
                process.kill()
                process.wait()
        except Exception as e:
            logger.error(f"Error stopping local process: {e}")
        finally:
            del self.active_processes[task_id]

    def _wait_for_health(self, health_url: str, timeout: int) -> None:
        """Wait for health check to pass.

        Args:
            health_url: URL to check
            timeout: Maximum time to wait in seconds

        Raises:
            RuntimeError: If health check times out
        """
        start_time = time.time()
        last_error = None

        while time.time() - start_time < timeout:
            try:
                response = requests.get(health_url, timeout=2)
                if response.status_code == 200:
                    logger.info(f"Health check passed for {health_url}")
                    return
                last_error = f"Status {response.status_code}"
            except requests.RequestException as e:
                last_error = str(e)

            time.sleep(1)

        raise RuntimeError(
            f"Health check failed for {health_url} after {timeout}s. Last error: {last_error}"
        )
