"""Runtime manager for Docker and Docker Compose environments."""

import time
import subprocess
import json
from typing import Optional, Dict, Any
from pathlib import Path
import tempfile
import shutil

from .types import (
    RuntimeConfig,
    RuntimeContext,
    RuntimeType,
    DockerRuntimeConfig,
    DockerComposeRuntimeConfig,
)


class RuntimeManager:
    """
    Manages runtime environments (Docker, Docker Compose).

    Handles lifecycle:
    - Starting containers/services
    - Health checking
    - Cleanup
    """

    def __init__(self, work_dir: Optional[str] = None):
        """
        Initialize runtime manager.

        Args:
            work_dir: Working directory for runtime files. If None, uses temp directory.
        """
        self.work_dir = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="rlenv_"))
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._active_runtimes: Dict[str, RuntimeContext] = {}

    def start_runtime(self, task_id: str, config: RuntimeConfig) -> RuntimeContext:
        """
        Start a runtime environment.

        Args:
            task_id: Unique task identifier
            config: Runtime configuration

        Returns:
            RuntimeContext with connection information
        """
        if config.runtime_type == RuntimeType.DOCKER:
            return self._start_docker(task_id, config)
        elif config.runtime_type == RuntimeType.DOCKER_COMPOSE:
            return self._start_compose(task_id, config)
        else:
            raise ValueError(f"Unsupported runtime type: {config.runtime_type}")

    def _start_docker(self, task_id: str, config: DockerRuntimeConfig) -> RuntimeContext:
        """Start a Docker container."""
        container_name = f"rlenv-{task_id}"

        # Build docker run command
        cmd = [
            "docker", "run",
            "-d",  # Detached
            "--name", container_name,
            "--memory", config.memory_limit,
            f"--cpus={config.cpu_limit}",
            "--network", config.network_mode,
        ]

        # Add environment variables
        for key, value in config.environment_vars.items():
            cmd.extend(["-e", f"{key}={value}"])

        # Add volumes
        for host_path, container_path in config.volumes.items():
            cmd.extend(["-v", f"{host_path}:{container_path}"])

        # Add ports
        for host_port, container_port in config.ports.items():
            cmd.extend(["-p", f"{host_port}:{container_port}"])

        # Add image
        cmd.append(config.image)

        # Run container
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            container_id = result.stdout.strip()

            # Get container IP and port
            main_url = self._get_container_url(container_id, config.ports)

            # Wait for container to be ready
            self._wait_for_ready(main_url, timeout=config.timeout)

            runtime_ctx = RuntimeContext(
                task_id=task_id,
                config=config,
                container_id=container_id,
                main_url=main_url,
                runtime_data={"container_name": container_name},
            )

            self._active_runtimes[task_id] = runtime_ctx
            return runtime_ctx

        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to start Docker container: {e.stderr}")
        except subprocess.TimeoutExpired:
            raise RuntimeError("Docker container start timed out")

    def _start_compose(self, task_id: str, config: DockerComposeRuntimeConfig) -> RuntimeContext:
        """Start Docker Compose services."""
        compose_file = Path(config.compose_file)
        if not compose_file.exists():
            raise FileNotFoundError(f"Compose file not found: {config.compose_file}")

        project_name = config.project_name or f"rlenv-{task_id}"

        # Build docker-compose up command
        cmd = [
            "docker-compose",
            "-f", str(compose_file),
            "-p", project_name,
            "up", "-d",
        ]

        # Start only specific services if specified
        if config.services:
            cmd.extend(config.services)

        # Set environment variables
        env = dict(config.environment_vars)

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
                env={**subprocess.os.environ, **env},
            )

            # Get service URLs
            service_urls = self._get_compose_service_urls(project_name, config.main_service)
            main_url = service_urls.get(config.main_service)

            if not main_url:
                raise RuntimeError(f"Main service '{config.main_service}' not found")

            # Wait for main service to be ready
            self._wait_for_ready(main_url, timeout=config.timeout)

            runtime_ctx = RuntimeContext(
                task_id=task_id,
                config=config,
                container_id=project_name,  # Use project name as identifier
                main_url=main_url,
                service_urls=service_urls,
                runtime_data={"project_name": project_name, "compose_file": str(compose_file)},
            )

            self._active_runtimes[task_id] = runtime_ctx
            return runtime_ctx

        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to start Docker Compose: {e.stderr}")
        except subprocess.TimeoutExpired:
            raise RuntimeError("Docker Compose start timed out")

    def _get_container_url(self, container_id: str, ports: Dict[int, int]) -> str:
        """Get URL for accessing container."""
        if not ports:
            # No exposed ports, return container IP
            try:
                result = subprocess.run(
                    ["docker", "inspect", "-f", "{{.NetworkSettings.IPAddress}}", container_id],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                ip = result.stdout.strip()
                return f"http://{ip}:8000"  # Default port
            except subprocess.CalledProcessError:
                return "http://localhost:8000"
        else:
            # Use first mapped port
            host_port = list(ports.keys())[0]
            return f"http://localhost:{host_port}"

    def _get_compose_service_urls(self, project_name: str, main_service: str) -> Dict[str, str]:
        """Get URLs for Docker Compose services."""
        try:
            # Get list of containers in the project
            result = subprocess.run(
                ["docker-compose", "-p", project_name, "ps", "--format", "json"],
                capture_output=True,
                text=True,
                check=True,
            )

            service_urls = {}
            for line in result.stdout.strip().split('\n'):
                if not line:
                    continue
                container_info = json.loads(line)
                service_name = container_info.get("Service")
                ports = container_info.get("Publishers", [])

                if ports:
                    # Use first published port
                    port = ports[0].get("PublishedPort", 8000)
                    service_urls[service_name] = f"http://localhost:{port}"

            return service_urls

        except (subprocess.CalledProcessError, json.JSONDecodeError):
            # Fallback
            return {main_service: "http://localhost:8000"}

    def _wait_for_ready(self, url: str, timeout: int = 30):
        """Wait for service to be ready."""
        import requests

        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                resp = requests.get(f"{url}/health", timeout=5)
                if resp.status_code == 200:
                    return
            except requests.RequestException:
                pass

            time.sleep(1)

        # Timeout reached, but don't fail - some services may not have /health endpoint
        # The actual step execution will fail if service is not ready

    def stop_runtime(self, task_id: str):
        """Stop and cleanup runtime environment."""
        runtime_ctx = self._active_runtimes.get(task_id)
        if not runtime_ctx:
            return

        config = runtime_ctx.config

        try:
            if config.runtime_type == RuntimeType.DOCKER:
                self._stop_docker(runtime_ctx)
            elif config.runtime_type == RuntimeType.DOCKER_COMPOSE:
                self._stop_compose(runtime_ctx)
        finally:
            self._active_runtimes.pop(task_id, None)

    def _stop_docker(self, runtime_ctx: RuntimeContext):
        """Stop Docker container."""
        container_id = runtime_ctx.container_id
        if not container_id:
            return

        try:
            # Stop container
            subprocess.run(
                ["docker", "stop", container_id],
                capture_output=True,
                timeout=30,
                check=False,
            )

            # Remove container
            subprocess.run(
                ["docker", "rm", container_id],
                capture_output=True,
                timeout=30,
                check=False,
            )
        except subprocess.TimeoutExpired:
            # Force kill if stop times out
            subprocess.run(
                ["docker", "kill", container_id],
                capture_output=True,
                check=False,
            )
            subprocess.run(
                ["docker", "rm", "-f", container_id],
                capture_output=True,
                check=False,
            )

    def _stop_compose(self, runtime_ctx: RuntimeContext):
        """Stop Docker Compose services."""
        project_name = runtime_ctx.runtime_data.get("project_name")
        compose_file = runtime_ctx.runtime_data.get("compose_file")

        if not project_name or not compose_file:
            return

        try:
            subprocess.run(
                ["docker-compose", "-f", compose_file, "-p", project_name, "down"],
                capture_output=True,
                timeout=60,
                check=False,
            )
        except subprocess.TimeoutExpired:
            # Force removal
            subprocess.run(
                ["docker-compose", "-f", compose_file, "-p", project_name, "down", "-v", "--remove-orphans"],
                capture_output=True,
                check=False,
            )

    def get_runtime(self, task_id: str) -> Optional[RuntimeContext]:
        """Get active runtime context."""
        return self._active_runtimes.get(task_id)

    def cleanup_all(self):
        """Cleanup all active runtimes."""
        for task_id in list(self._active_runtimes.keys()):
            self.stop_runtime(task_id)

        # Cleanup work directory
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir, ignore_errors=True)

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.cleanup_all()
