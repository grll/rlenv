"""Runtime management for Docker and Docker Compose environments."""

import os
import time
import subprocess
import tempfile
from pathlib import Path
from typing import Optional
import yaml

from .types import (
    RuntimeConfig,
    RuntimeContext,
    DockerRuntimeConfig,
    DockerComposeRuntimeConfig,
    ServiceConfig
)


class RuntimeManager:
    """Manages runtime environments (Docker/Compose)."""

    def __init__(self):
        self._active_containers: list[str] = []
        self._active_compose_projects: list[str] = []

    def start(self, config: RuntimeConfig) -> RuntimeContext:
        """Start runtime environment based on configuration.

        Args:
            config: Runtime configuration

        Returns:
            RuntimeContext with connection information
        """
        if isinstance(config, DockerRuntimeConfig):
            return self._start_docker(config)
        elif isinstance(config, DockerComposeRuntimeConfig):
            return self._start_compose(config)
        else:
            raise ValueError(f"Unknown runtime config type: {type(config)}")

    def stop(self, context: RuntimeContext) -> None:
        """Stop and cleanup runtime environment.

        Args:
            context: Runtime context to cleanup
        """
        if context.container_id:
            # Single container
            try:
                subprocess.run(
                    ["docker", "stop", context.container_id],
                    check=True,
                    capture_output=True,
                    timeout=30
                )
                subprocess.run(
                    ["docker", "rm", context.container_id],
                    check=True,
                    capture_output=True,
                    timeout=30
                )
                if context.container_id in self._active_containers:
                    self._active_containers.remove(context.container_id)
            except Exception as e:
                print(f"Warning: Failed to cleanup container {context.container_id}: {e}")

        elif "compose_project" in context.metadata:
            # Compose project
            project_name = context.metadata["compose_project"]
            try:
                subprocess.run(
                    ["docker", "compose", "-p", project_name, "down", "-v"],
                    check=True,
                    capture_output=True,
                    timeout=60
                )
                if project_name in self._active_compose_projects:
                    self._active_compose_projects.remove(project_name)
            except Exception as e:
                print(f"Warning: Failed to cleanup compose project {project_name}: {e}")

    def cleanup_all(self) -> None:
        """Cleanup all active runtime environments."""
        # Cleanup containers
        for container_id in self._active_containers[:]:
            try:
                subprocess.run(
                    ["docker", "stop", container_id],
                    check=True,
                    capture_output=True,
                    timeout=30
                )
                subprocess.run(
                    ["docker", "rm", container_id],
                    check=True,
                    capture_output=True,
                    timeout=30
                )
                self._active_containers.remove(container_id)
            except Exception as e:
                print(f"Warning: Failed to cleanup container {container_id}: {e}")

        # Cleanup compose projects
        for project_name in self._active_compose_projects[:]:
            try:
                subprocess.run(
                    ["docker", "compose", "-p", project_name, "down", "-v"],
                    check=True,
                    capture_output=True,
                    timeout=60
                )
                self._active_compose_projects.remove(project_name)
            except Exception as e:
                print(f"Warning: Failed to cleanup compose project {project_name}: {e}")

    def _start_docker(self, config: DockerRuntimeConfig) -> RuntimeContext:
        """Start a Docker container."""
        cmd = ["docker", "run", "-d"]

        # Add ports
        for port_mapping in config.ports:
            cmd.extend(["-p", port_mapping])

        # Add environment variables
        for key, value in config.environment.items():
            cmd.extend(["-e", f"{key}={value}"])

        # Add volumes
        for volume in config.volumes:
            cmd.extend(["-v", volume])

        # Add image
        cmd.append(config.image)

        # Add command if specified
        if config.command:
            cmd.extend(config.command.split())

        # Run container
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=60
        )

        container_id = result.stdout.strip()
        self._active_containers.append(container_id)

        # Get container info
        inspect_result = subprocess.run(
            ["docker", "inspect", container_id],
            check=True,
            capture_output=True,
            text=True,
            timeout=30
        )

        import json
        container_info = json.loads(inspect_result.stdout)[0]
        container_name = container_info["Name"].lstrip("/")

        # Extract port mappings
        main_url = None
        port_bindings = container_info.get("NetworkSettings", {}).get("Ports", {})

        for container_port, host_bindings in port_bindings.items():
            if host_bindings:
                host_port = host_bindings[0]["HostPort"]
                if not main_url:
                    main_url = f"http://localhost:{host_port}"
                    break

        # Wait for container to be ready
        self._wait_for_container(container_id)

        return RuntimeContext(
            container_id=container_id,
            container_name=container_name,
            main_url=main_url,
            metadata={"config": config.to_dict()}
        )

    def _start_compose(self, config: DockerComposeRuntimeConfig) -> RuntimeContext:
        """Start Docker Compose services."""
        project_name = f"rlenv_{int(time.time())}_{os.getpid()}"

        # Create temporary directory for compose file if needed
        temp_dir = None
        compose_file_path = config.compose_file

        if not compose_file_path and config.services:
            # Generate compose file from services
            temp_dir = tempfile.mkdtemp()
            compose_file_path = os.path.join(temp_dir, "docker-compose.yml")

            compose_dict = {
                "version": "3.8",
                "services": {}
            }

            for service_name, service_config in config.services.items():
                service_dict = {
                    "image": service_config.image
                }

                if service_config.command:
                    service_dict["command"] = service_config.command

                if service_config.environment:
                    service_dict["environment"] = service_config.environment

                if service_config.ports:
                    service_dict["ports"] = service_config.ports

                if service_config.volumes:
                    service_dict["volumes"] = service_config.volumes

                if service_config.depends_on:
                    service_dict["depends_on"] = service_config.depends_on

                if service_config.healthcheck:
                    service_dict["healthcheck"] = service_config.healthcheck

                compose_dict["services"][service_name] = service_dict

            with open(compose_file_path, 'w') as f:
                yaml.dump(compose_dict, f)

        if not compose_file_path:
            raise ValueError("Either compose_file or services must be provided")

        # Start compose services
        subprocess.run(
            ["docker", "compose", "-f", compose_file_path, "-p", project_name, "up", "-d"],
            check=True,
            capture_output=True,
            timeout=120
        )

        self._active_compose_projects.append(project_name)

        # Get service URLs
        ps_result = subprocess.run(
            ["docker", "compose", "-f", compose_file_path, "-p", project_name, "ps", "--format", "json"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30
        )

        import json
        services_info = []
        for line in ps_result.stdout.strip().split('\n'):
            if line:
                services_info.append(json.loads(line))

        service_urls = {}
        main_url = None

        for service_info in services_info:
            service_name = service_info.get("Service", "")
            publishers = service_info.get("Publishers", [])

            if publishers:
                for pub in publishers:
                    if "PublishedPort" in pub:
                        port = pub["PublishedPort"]
                        url = f"http://localhost:{port}"
                        service_urls[service_name] = url

                        if service_name == config.main_service:
                            main_url = url

        # Wait for services to be ready
        time.sleep(5)  # Simple wait, could add health checks

        context = RuntimeContext(
            main_url=main_url,
            service_urls=service_urls,
            metadata={
                "compose_project": project_name,
                "compose_file": compose_file_path,
                "temp_dir": temp_dir,
                "config": config.to_dict()
            }
        )

        return context

    def _wait_for_container(self, container_id: str, timeout: int = 30) -> None:
        """Wait for container to be ready."""
        start_time = time.time()

        while time.time() - start_time < timeout:
            result = subprocess.run(
                ["docker", "inspect", "-f", "{{.State.Running}}", container_id],
                capture_output=True,
                text=True,
                timeout=10
            )

            if result.returncode == 0 and result.stdout.strip() == "true":
                # Container is running, wait a bit more for services to start
                time.sleep(2)
                return

            time.sleep(1)

        raise TimeoutError(f"Container {container_id} did not start within {timeout} seconds")
