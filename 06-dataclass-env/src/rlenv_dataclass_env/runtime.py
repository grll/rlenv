"""
Runtime management for Docker and Docker Compose environments.

This module handles the lifecycle of container runtimes, including:
- Starting and stopping containers
- Port mapping and service discovery
- Health checking
- Resource cleanup
"""

import time
import uuid
import yaml
import docker
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Dict, Any
from .types import (
    Task,
    RuntimeContext,
    DockerRuntimeConfig,
    DockerComposeRuntimeConfig,
    RuntimeType
)
from .shortcuts import http_health_check


class RuntimeManager:
    """
    Manages Docker and Docker Compose runtimes for RL environments.

    Handles the full lifecycle:
    1. Start runtime based on configuration
    2. Wait for services to be ready
    3. Provide service URLs for interaction
    4. Clean up on shutdown
    """

    def __init__(self, auto_cleanup: bool = True):
        """
        Initialize RuntimeManager.

        Args:
            auto_cleanup: Automatically cleanup resources on errors
        """
        self.auto_cleanup = auto_cleanup
        self.docker_client = docker.from_env()
        self.active_runtimes: Dict[str, RuntimeContext] = {}

    def start(
        self,
        task: Task,
        config: Any,
        wait_for_ready: bool = True,
        health_check_endpoint: str = "/health",
        max_wait: int = 60
    ) -> RuntimeContext:
        """
        Start a runtime based on configuration.

        Args:
            task: Task for this runtime
            config: Runtime configuration (Docker or DockerCompose)
            wait_for_ready: Wait for service to be ready
            health_check_endpoint: Endpoint for health checking
            max_wait: Maximum seconds to wait for ready

        Returns:
            RuntimeContext with service URLs

        Raises:
            RuntimeError: If runtime fails to start
        """
        runtime_id = f"{task.id}_{uuid.uuid4().hex[:8]}"

        if isinstance(config, DockerRuntimeConfig):
            context = self._start_docker(runtime_id, task, config)
        elif isinstance(config, DockerComposeRuntimeConfig):
            context = self._start_compose(runtime_id, task, config)
        else:
            raise ValueError(f"Unknown runtime config type: {type(config)}")

        self.active_runtimes[runtime_id] = context

        if wait_for_ready and context.main_url:
            self._wait_for_ready(
                context.main_url,
                health_check_endpoint,
                max_wait
            )

        return context

    def _start_docker(
        self,
        runtime_id: str,
        task: Task,
        config: DockerRuntimeConfig
    ) -> RuntimeContext:
        """Start a single Docker container."""
        try:
            # Prepare port bindings
            port_bindings = {}
            for host_port, container_port in config.ports.items():
                port_bindings[f"{container_port}/tcp"] = int(host_port)

            # Start container
            container = self.docker_client.containers.run(
                image=config.image,
                command=config.command,
                environment=config.environment,
                ports=port_bindings,
                volumes=config.volumes,
                network=config.network,
                detach=config.detach,
                auto_remove=config.auto_remove,
                name=f"rlenv_{runtime_id}"
            )

            # Determine main URL
            main_url = None
            if config.ports:
                # Get first port
                first_host_port = list(config.ports.keys())[0]
                main_url = f"http://localhost:{first_host_port}"

            return RuntimeContext(
                runtime_id=runtime_id,
                task=task,
                config=config,
                main_url=main_url,
                metadata={
                    "container_id": container.id,
                    "container_name": container.name,
                    "type": "docker"
                }
            )

        except docker.errors.DockerException as e:
            raise RuntimeError(f"Failed to start Docker container: {e}")

    def _start_compose(
        self,
        runtime_id: str,
        task: Task,
        config: DockerComposeRuntimeConfig
    ) -> RuntimeContext:
        """Start Docker Compose services."""
        try:
            # Prepare project name
            project_name = config.project_name or f"rlenv_{runtime_id}"

            # Handle compose file
            if config.compose_file:
                compose_path = Path(config.compose_file)
            else:
                # Generate compose file from services
                compose_dict = config.to_compose_yaml()
                compose_path = self._write_temp_compose(compose_dict, runtime_id)

            # Start services
            subprocess.run(
                ["docker-compose", "-f", str(compose_path), "-p", project_name, "up", "-d"],
                check=True,
                capture_output=True,
                text=True
            )

            # Get service URLs
            service_urls = self._get_compose_urls(project_name, config.services)
            main_url = service_urls.get(config.main_service)

            return RuntimeContext(
                runtime_id=runtime_id,
                task=task,
                config=config,
                main_url=main_url,
                service_urls=service_urls,
                metadata={
                    "project_name": project_name,
                    "compose_file": str(compose_path),
                    "type": "docker_compose"
                }
            )

        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to start Docker Compose: {e.stderr}")
        except Exception as e:
            raise RuntimeError(f"Failed to start Docker Compose: {e}")

    def _write_temp_compose(self, compose_dict: Dict[str, Any], runtime_id: str) -> Path:
        """Write a temporary Docker Compose file."""
        temp_dir = Path(tempfile.gettempdir()) / "rlenv"
        temp_dir.mkdir(exist_ok=True)

        compose_path = temp_dir / f"compose_{runtime_id}.yml"
        with open(compose_path, 'w') as f:
            yaml.dump(compose_dict, f)

        return compose_path

    def _get_compose_urls(
        self,
        project_name: str,
        services: Dict[str, Any]
    ) -> Dict[str, str]:
        """Get service URLs for Docker Compose services."""
        urls = {}

        try:
            # List containers for this project
            result = subprocess.run(
                ["docker-compose", "-p", project_name, "ps", "-q"],
                capture_output=True,
                text=True,
                check=True
            )

            container_ids = result.stdout.strip().split('\n')

            for container_id in container_ids:
                if not container_id:
                    continue

                # Get container info
                container = self.docker_client.containers.get(container_id)

                # Get service name from labels
                service_name = container.labels.get("com.docker.compose.service", "")

                if service_name and service_name in services:
                    # Get ports
                    service_config = services[service_name]
                    if hasattr(service_config, 'ports') and service_config.ports:
                        first_port = list(service_config.ports.keys())[0]
                        urls[service_name] = f"http://localhost:{first_port}"

        except Exception:
            # Fallback: use configured ports
            for service_name, service_config in services.items():
                if hasattr(service_config, 'ports') and service_config.ports:
                    first_port = list(service_config.ports.keys())[0]
                    urls[service_name] = f"http://localhost:{first_port}"

        return urls

    def _wait_for_ready(
        self,
        url: str,
        health_endpoint: str,
        max_wait: int
    ) -> None:
        """
        Wait for service to be ready.

        Args:
            url: Service URL
            health_endpoint: Health check endpoint
            max_wait: Maximum seconds to wait

        Raises:
            RuntimeError: If service doesn't become ready
        """
        start_time = time.time()

        while time.time() - start_time < max_wait:
            if http_health_check(url, health_endpoint):
                return

            time.sleep(1)

        raise RuntimeError(f"Service at {url} did not become ready in {max_wait}s")

    def stop(self, runtime_id: str) -> None:
        """
        Stop and cleanup a runtime.

        Args:
            runtime_id: Runtime ID to stop
        """
        if runtime_id not in self.active_runtimes:
            return

        context = self.active_runtimes[runtime_id]

        try:
            if context.metadata.get("type") == "docker":
                self._stop_docker(context)
            elif context.metadata.get("type") == "docker_compose":
                self._stop_compose(context)
        finally:
            del self.active_runtimes[runtime_id]

    def _stop_docker(self, context: RuntimeContext) -> None:
        """Stop a Docker container."""
        try:
            container_id = context.metadata.get("container_id")
            if container_id:
                container = self.docker_client.containers.get(container_id)
                container.stop(timeout=10)
                # Remove if not auto_remove
                if not context.config.auto_remove:
                    container.remove()
        except docker.errors.NotFound:
            pass  # Already removed
        except Exception as e:
            print(f"Warning: Error stopping container: {e}")

    def _stop_compose(self, context: RuntimeContext) -> None:
        """Stop Docker Compose services."""
        try:
            project_name = context.metadata.get("project_name")
            compose_file = context.metadata.get("compose_file")

            if project_name and compose_file:
                subprocess.run(
                    ["docker-compose", "-f", compose_file, "-p", project_name, "down"],
                    capture_output=True,
                    timeout=30
                )

                # Remove temporary compose file if it was generated
                if compose_file.startswith(str(tempfile.gettempdir())):
                    Path(compose_file).unlink(missing_ok=True)

        except Exception as e:
            print(f"Warning: Error stopping compose services: {e}")

    def stop_all(self) -> None:
        """Stop all active runtimes."""
        runtime_ids = list(self.active_runtimes.keys())
        for runtime_id in runtime_ids:
            try:
                self.stop(runtime_id)
            except Exception as e:
                print(f"Error stopping runtime {runtime_id}: {e}")

    def get_context(self, runtime_id: str) -> Optional[RuntimeContext]:
        """Get context for an active runtime."""
        return self.active_runtimes.get(runtime_id)

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - cleanup all runtimes."""
        self.stop_all()

    def __del__(self):
        """Cleanup on deletion."""
        if self.auto_cleanup:
            try:
                self.stop_all()
            except Exception:
                pass
