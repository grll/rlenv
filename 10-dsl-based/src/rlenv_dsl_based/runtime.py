"""Runtime management for Docker and Docker Compose."""

import subprocess
import time
import socket
from pathlib import Path
from typing import Dict, Any, Optional
from jinja2 import Template

from .types import RuntimeType, RuntimeInfo, Task


class RuntimeManager:
    """Manage Docker and Docker Compose runtimes."""

    def __init__(self):
        self.active_runtimes: Dict[str, RuntimeInfo] = {}

    def start_runtime(self, task: Task, runtime_config: Dict[str, Any], runtime_type: str = "docker") -> RuntimeInfo:
        """Start a runtime for a task."""
        runtime_id = f"rlenv-{task.id}"

        if runtime_type == "docker":
            return self._start_docker(runtime_id, task, runtime_config)
        elif runtime_type == "compose":
            return self._start_compose(runtime_id, task, runtime_config)
        else:
            raise ValueError(f"Unknown runtime type: {runtime_type}")

    def stop_runtime(self, runtime_info: RuntimeInfo) -> None:
        """Stop a runtime."""
        if runtime_info.type == RuntimeType.DOCKER:
            self._stop_docker(runtime_info)
        elif runtime_info.type == RuntimeType.COMPOSE:
            self._stop_compose(runtime_info)

        # Remove from active runtimes
        if runtime_info.container_id in self.active_runtimes:
            del self.active_runtimes[runtime_info.container_id]

    def _start_docker(self, runtime_id: str, task: Task, config: Dict[str, Any]) -> RuntimeInfo:
        """Start a Docker container."""
        # Render image name with template if needed
        image = config.get('image', 'python:3.11')
        if '{{' in image:
            template = Template(image)
            image = template.render(task=task)

        # Find available port
        port = self._find_free_port()

        # Build docker run command
        cmd = [
            'docker', 'run', '-d',
            '--name', runtime_id,
            '-p', f'{port}:8000',
            '--rm',
            image
        ]

        # Add command if specified
        if 'command' in config:
            cmd.append(config['command'])
        else:
            # Default: start a simple HTTP server
            cmd.extend(['python', '-m', 'http.server', '8000'])

        try:
            # Run container
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            container_id = result.stdout.strip()

            # Wait for container to be ready
            time.sleep(1)

            # Create runtime info
            runtime_info = RuntimeInfo(
                type=RuntimeType.DOCKER,
                main_url=f"http://localhost:{port}",
                container_id=container_id,
                metadata={'image': image, 'port': port}
            )

            self.active_runtimes[container_id] = runtime_info
            return runtime_info

        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to start Docker container: {e.stderr}")

    def _stop_docker(self, runtime_info: RuntimeInfo) -> None:
        """Stop a Docker container."""
        if runtime_info.container_id:
            try:
                subprocess.run(
                    ['docker', 'stop', runtime_info.container_id],
                    capture_output=True,
                    timeout=10
                )
            except subprocess.TimeoutExpired:
                # Force kill if stop times out
                subprocess.run(
                    ['docker', 'kill', runtime_info.container_id],
                    capture_output=True
                )

    def _start_compose(self, runtime_id: str, task: Task, config: Dict[str, Any]) -> RuntimeInfo:
        """Start Docker Compose services."""
        # Render compose file path with template if needed
        compose_file = config.get('compose_file', 'docker-compose.yml')
        if '{{' in compose_file:
            template = Template(compose_file)
            compose_file = template.render(task=task)

        compose_path = Path(compose_file)
        if not compose_path.exists():
            raise FileNotFoundError(f"Docker Compose file not found: {compose_file}")

        # Get main service name
        main_service = config.get('main_service', 'app')

        # Project name
        project_name = runtime_id

        try:
            # Start compose services
            cmd = [
                'docker-compose',
                '-f', str(compose_path),
                '-p', project_name,
                'up', '-d'
            ]

            subprocess.run(cmd, capture_output=True, text=True, check=True)

            # Wait for services to be ready
            time.sleep(2)

            # Get main service port
            port_cmd = [
                'docker-compose',
                '-f', str(compose_path),
                '-p', project_name,
                'port', main_service, '8000'
            ]

            result = subprocess.run(port_cmd, capture_output=True, text=True)
            if result.returncode == 0:
                # Parse port from output (format: 0.0.0.0:PORT)
                port_str = result.stdout.strip()
                if ':' in port_str:
                    port = port_str.split(':')[1]
                else:
                    port = '8000'
            else:
                port = '8000'

            # Create runtime info
            runtime_info = RuntimeInfo(
                type=RuntimeType.COMPOSE,
                main_url=f"http://localhost:{port}",
                service_name=main_service,
                metadata={
                    'compose_file': str(compose_path),
                    'project_name': project_name,
                    'port': port
                }
            )

            self.active_runtimes[project_name] = runtime_info
            return runtime_info

        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to start Docker Compose: {e.stderr}")

    def _stop_compose(self, runtime_info: RuntimeInfo) -> None:
        """Stop Docker Compose services."""
        compose_file = runtime_info.metadata.get('compose_file')
        project_name = runtime_info.metadata.get('project_name')

        if compose_file and project_name:
            try:
                cmd = [
                    'docker-compose',
                    '-f', compose_file,
                    '-p', project_name,
                    'down'
                ]
                subprocess.run(cmd, capture_output=True, timeout=30)
            except subprocess.TimeoutExpired:
                # Force remove
                subprocess.run(
                    ['docker-compose', '-f', compose_file, '-p', project_name, 'down', '-v'],
                    capture_output=True
                )

    def _find_free_port(self) -> int:
        """Find a free port."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(('', 0))
            s.listen(1)
            port = s.getsockname()[1]
        return port

    def cleanup_all(self) -> None:
        """Clean up all active runtimes."""
        for runtime_info in list(self.active_runtimes.values()):
            try:
                self.stop_runtime(runtime_info)
            except Exception:
                pass
