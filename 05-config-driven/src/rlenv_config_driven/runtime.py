"""Runtime management for config-driven environments."""

import subprocess
import time
import json
from typing import Any
from pathlib import Path

from .types import RuntimeType, RuntimeInfo, TaskDict
from .schema import RuntimeConfigSchema
from .templates import TemplateEngine


class RuntimeManager:
    """Manages runtime environments (Docker, Docker Compose, local)."""

    def __init__(self, config: RuntimeConfigSchema, template_engine: TemplateEngine):
        """Initialize runtime manager.

        Args:
            config: Runtime configuration
            template_engine: Template engine for dynamic config
        """
        self.config = config
        self.template_engine = template_engine
        self.runtime_info: RuntimeInfo | None = None
        self._container_id: str | None = None
        self._compose_project: str | None = None

    def start(self, task: TaskDict) -> RuntimeInfo:
        """Start the runtime environment for a task.

        Args:
            task: Task to run

        Returns:
            Runtime information
        """
        context = {'task': task}

        # Determine runtime type (could be dynamic based on task)
        runtime_type = self.config.type

        if runtime_type == RuntimeType.DOCKER:
            return self._start_docker(task, context)
        elif runtime_type == RuntimeType.DOCKER_COMPOSE:
            return self._start_docker_compose(task, context)
        elif runtime_type == RuntimeType.LOCAL:
            return self._start_local()
        else:
            raise ValueError(f"Unsupported runtime type: {runtime_type}")

    def stop(self) -> None:
        """Stop the runtime environment."""
        if not self.runtime_info:
            return

        try:
            if self.runtime_info['type'] == 'docker' and self._container_id:
                self._stop_docker()
            elif self.runtime_info['type'] == 'docker-compose' and self._compose_project:
                self._stop_docker_compose()
            # Local runtime doesn't need cleanup
        finally:
            self.runtime_info = None
            self._container_id = None
            self._compose_project = None

    def _start_docker(self, task: TaskDict, context: dict[str, Any]) -> RuntimeInfo:
        """Start a Docker container.

        Args:
            task: Task to run
            context: Template context

        Returns:
            Runtime information
        """
        # Determine image (could be from template)
        if self.config.image_template:
            image = self.template_engine.render(self.config.image_template, context)
        elif self.config.image:
            image = self.config.image
        else:
            raise ValueError("No image or image_template specified for Docker runtime")

        # Build docker run command
        cmd = ['docker', 'run', '-d']

        # Add environment variables
        for key, value in self.config.environment.items():
            rendered_value = self.template_engine.render_if_template(value, context)
            cmd.extend(['-e', f'{key}={rendered_value}'])

        # Add volumes
        for volume in self.config.volumes:
            rendered_volume = self.template_engine.render_if_template(volume, context)
            cmd.extend(['-v', rendered_volume])

        # Add ports
        for container_port, host_port in self.config.ports.items():
            cmd.extend(['-p', f'{host_port}:{container_port}'])

        # Add network mode
        if self.config.network_mode:
            cmd.extend(['--network', self.config.network_mode])

        # Add image
        cmd.append(image)

        # Run container
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            container_id = result.stdout.strip()
            self._container_id = container_id

            # Wait for container to be ready
            time.sleep(2)

            # Get container info
            endpoint = self._get_container_endpoint(container_id)

            self.runtime_info = RuntimeInfo(
                type='docker',
                container_id=container_id,
                service_name=None,
                endpoint=endpoint
            )

            return self.runtime_info

        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to start Docker container: {e.stderr}")

    def _stop_docker(self) -> None:
        """Stop and remove Docker container."""
        if not self._container_id:
            return

        try:
            # Stop container
            subprocess.run(
                ['docker', 'stop', self._container_id],
                capture_output=True,
                check=True
            )
            # Remove container
            subprocess.run(
                ['docker', 'rm', self._container_id],
                capture_output=True,
                check=True
            )
        except subprocess.CalledProcessError as e:
            print(f"Warning: Failed to stop Docker container: {e}")

    def _start_docker_compose(self, task: TaskDict, context: dict[str, Any]) -> RuntimeInfo:
        """Start Docker Compose services.

        Args:
            task: Task to run
            context: Template context

        Returns:
            Runtime information
        """
        # Determine compose file (could be from rules)
        if self.config.compose_rules:
            compose_file = self.template_engine.select_by_rules(
                [rule.model_dump() for rule in self.config.compose_rules],
                context,
                value_key='compose_file'
            )
        elif self.config.compose_file:
            compose_file = self.config.compose_file
        else:
            raise ValueError("No compose_file or compose_rules specified")

        # Generate unique project name
        project_name = f"rlenv_{task.get('id', 'default')}_{int(time.time())}"
        self._compose_project = project_name

        # Build docker-compose command
        cmd = [
            'docker-compose',
            '-f', compose_file,
            '-p', project_name,
            'up', '-d'
        ]

        # Set environment variables
        env = {}
        for key, value in self.config.environment.items():
            rendered_value = self.template_engine.render_if_template(value, context)
            env[key] = rendered_value

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                env={**subprocess.os.environ, **env}
            )

            # Wait for services to be ready
            time.sleep(5)

            # Get service endpoint (assume first service)
            endpoint = self._get_compose_endpoint(project_name)

            self.runtime_info = RuntimeInfo(
                type='docker-compose',
                container_id=None,
                service_name=project_name,
                endpoint=endpoint
            )

            return self.runtime_info

        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to start Docker Compose: {e.stderr}")

    def _stop_docker_compose(self) -> None:
        """Stop and remove Docker Compose services."""
        if not self._compose_project:
            return

        try:
            # Get compose file from config
            compose_file = self.config.compose_file or "docker-compose.yml"

            # Stop and remove
            subprocess.run(
                ['docker-compose', '-p', self._compose_project, 'down', '-v'],
                capture_output=True,
                check=True
            )
        except subprocess.CalledProcessError as e:
            print(f"Warning: Failed to stop Docker Compose: {e}")

    def _start_local(self) -> RuntimeInfo:
        """Start local runtime (no container).

        Returns:
            Runtime information
        """
        self.runtime_info = RuntimeInfo(
            type='local',
            container_id=None,
            service_name=None,
            endpoint='http://localhost:8000'  # Default local endpoint
        )
        return self.runtime_info

    def _get_container_endpoint(self, container_id: str) -> str:
        """Get the endpoint URL for a container.

        Args:
            container_id: Container ID

        Returns:
            Endpoint URL
        """
        try:
            # Get container port mappings
            result = subprocess.run(
                ['docker', 'inspect', container_id],
                capture_output=True,
                text=True,
                check=True
            )

            inspect_data = json.loads(result.stdout)[0]
            port_bindings = inspect_data.get('NetworkSettings', {}).get('Ports', {})

            # Find first mapped port
            for container_port, bindings in port_bindings.items():
                if bindings:
                    host_port = bindings[0]['HostPort']
                    return f"http://localhost:{host_port}"

            # If no port mapping, try to get container IP
            ip_address = inspect_data['NetworkSettings']['IPAddress']
            if ip_address:
                return f"http://{ip_address}:8000"  # Assume default port

            return "http://localhost:8000"  # Fallback

        except Exception as e:
            print(f"Warning: Failed to get container endpoint: {e}")
            return "http://localhost:8000"

    def _get_compose_endpoint(self, project_name: str) -> str:
        """Get the endpoint URL for a compose project.

        Args:
            project_name: Project name

        Returns:
            Endpoint URL
        """
        try:
            # List containers in project
            result = subprocess.run(
                ['docker-compose', '-p', project_name, 'ps', '-q'],
                capture_output=True,
                text=True,
                check=True
            )

            container_ids = result.stdout.strip().split('\n')
            if container_ids and container_ids[0]:
                # Get endpoint from first container
                return self._get_container_endpoint(container_ids[0])

        except Exception as e:
            print(f"Warning: Failed to get compose endpoint: {e}")

        return "http://localhost:8000"  # Fallback

    def execute_command(self, command: str) -> tuple[str, str, int]:
        """Execute a command in the runtime environment.

        Args:
            command: Command to execute

        Returns:
            Tuple of (stdout, stderr, return_code)
        """
        if not self.runtime_info:
            raise RuntimeError("Runtime not started")

        if self.runtime_info['type'] == 'docker':
            return self._execute_in_docker(command)
        elif self.runtime_info['type'] == 'docker-compose':
            return self._execute_in_compose(command)
        elif self.runtime_info['type'] == 'local':
            return self._execute_local(command)
        else:
            raise ValueError(f"Unsupported runtime type: {self.runtime_info['type']}")

    def _execute_in_docker(self, command: str) -> tuple[str, str, int]:
        """Execute command in Docker container."""
        if not self._container_id:
            raise RuntimeError("No container running")

        try:
            result = subprocess.run(
                ['docker', 'exec', self._container_id, 'sh', '-c', command],
                capture_output=True,
                text=True,
                timeout=60
            )
            return result.stdout, result.stderr, result.returncode
        except subprocess.TimeoutExpired:
            return "", "Command timed out", 124
        except Exception as e:
            return "", str(e), 1

    def _execute_in_compose(self, command: str) -> tuple[str, str, int]:
        """Execute command in Docker Compose service."""
        if not self._compose_project:
            raise RuntimeError("No compose project running")

        try:
            # Execute in first service
            result = subprocess.run(
                ['docker-compose', '-p', self._compose_project, 'exec', '-T', 'app', 'sh', '-c', command],
                capture_output=True,
                text=True,
                timeout=60
            )
            return result.stdout, result.stderr, result.returncode
        except subprocess.TimeoutExpired:
            return "", "Command timed out", 124
        except Exception as e:
            return "", str(e), 1

    def _execute_local(self, command: str) -> tuple[str, str, int]:
        """Execute command locally."""
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=60
            )
            return result.stdout, result.stderr, result.returncode
        except subprocess.TimeoutExpired:
            return "", "Command timed out", 124
        except Exception as e:
            return "", str(e), 1
