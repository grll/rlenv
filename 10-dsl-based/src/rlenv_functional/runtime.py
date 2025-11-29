"""Functional runtime management for Docker, Docker Compose, and local execution.

Pure functions for managing runtime environments without classes.
"""

import subprocess
import tempfile
import time
import json
import os
from pathlib import Path
from typing import Callable
from .types import (
    RuntimeConfig,
    RuntimeContext,
    RuntimeType,
    DockerRuntimeConfig,
    DockerComposeRuntimeConfig,
    LocalRuntimeConfig,
    CommandResult,
)


# Type alias for cleanup functions
CleanupFn = Callable[[], None]


def create_runtime(config: RuntimeConfig) -> tuple[RuntimeContext, CleanupFn]:
    """Create a runtime environment from configuration.

    Args:
        config: Runtime configuration

    Returns:
        Tuple of (RuntimeContext, cleanup_function)

    Example:
        >>> config = DockerRuntimeConfig(image="python:3.11")
        >>> ctx, cleanup = create_runtime(config)
        >>> try:
        ...     result = execute_command(ctx, "python --version")
        ... finally:
        ...     cleanup()
    """
    if config.runtime_type == RuntimeType.DOCKER:
        return _create_docker_runtime(config)
    elif config.runtime_type == RuntimeType.DOCKER_COMPOSE:
        return _create_docker_compose_runtime(config)
    elif config.runtime_type == RuntimeType.LOCAL:
        return _create_local_runtime(config)
    else:
        raise ValueError(f"Unknown runtime type: {config.runtime_type}")


def _create_docker_runtime(config: DockerRuntimeConfig) -> tuple[RuntimeContext, CleanupFn]:
    """Create Docker runtime."""
    # Build docker run command
    cmd = ["docker", "run", "-d", "--rm"]

    # Add environment variables
    for key, value in config.environment.items():
        cmd.extend(["-e", f"{key}={value}"])

    # Add volumes
    for host_path, container_path in config.volumes.items():
        cmd.extend(["-v", f"{host_path}:{container_path}"])

    # Add network mode
    cmd.extend(["--network", config.network_mode])

    # Add image
    cmd.append(config.image)

    # Add command if specified
    if config.command:
        cmd.extend(config.command.split())
    else:
        # Keep container running
        cmd.extend(["tail", "-f", "/dev/null"])

    # Run container
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        raise RuntimeError(f"Failed to start container: {result.stderr}")

    container_id = result.stdout.strip()

    # Create context
    ctx = RuntimeContext(config=config, container_id=container_id)

    # Create cleanup function
    def cleanup():
        if container_id:
            subprocess.run(
                ["docker", "stop", container_id],
                capture_output=True,
                timeout=10
            )

    return ctx, cleanup


def _create_docker_compose_runtime(config: DockerComposeRuntimeConfig) -> tuple[RuntimeContext, CleanupFn]:
    """Create Docker Compose runtime."""
    # Create temporary project name
    project_name = f"rlenv_{int(time.time() * 1000)}"

    # Build environment
    env = {**os.environ, **config.environment}

    # Start services
    cmd = [
        "docker-compose",
        "-f", config.compose_file,
        "-p", project_name,
        "up", "-d", config.service_name
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)
    if result.returncode != 0:
        raise RuntimeError(f"Failed to start compose services: {result.stderr}")

    # Get container ID
    ps_cmd = [
        "docker-compose",
        "-f", config.compose_file,
        "-p", project_name,
        "ps", "-q", config.service_name
    ]
    ps_result = subprocess.run(ps_cmd, capture_output=True, text=True, env=env, timeout=10)
    container_id = ps_result.stdout.strip()

    # Create context
    ctx = RuntimeContext(
        config=config,
        container_id=container_id,
        metadata={"project_name": project_name}
    )

    # Create cleanup function
    def cleanup():
        subprocess.run(
            ["docker-compose", "-f", config.compose_file, "-p", project_name, "down"],
            capture_output=True,
            timeout=30
        )

    return ctx, cleanup


def _create_local_runtime(config: LocalRuntimeConfig) -> tuple[RuntimeContext, CleanupFn]:
    """Create local runtime."""
    # Create working directory if it doesn't exist
    working_dir = Path(config.working_dir)
    created_dir = False

    if not working_dir.exists():
        working_dir.mkdir(parents=True, exist_ok=True)
        created_dir = True

    # Create context
    ctx = RuntimeContext(
        config=config,
        working_dir=str(working_dir),
        metadata={"created_dir": created_dir}
    )

    # Create cleanup function
    def cleanup():
        # Only remove directory if we created it
        if created_dir and working_dir.exists():
            import shutil
            shutil.rmtree(working_dir)

    return ctx, cleanup


def execute_command(
    ctx: RuntimeContext,
    command: str,
    timeout: int | None = None
) -> CommandResult:
    """Execute a command in the runtime environment.

    Args:
        ctx: Runtime context
        command: Command to execute
        timeout: Optional timeout in seconds

    Returns:
        CommandResult with stdout, stderr, exit code

    Example:
        >>> result = execute_command(ctx, "ls -la")
        >>> print(result.stdout)
    """
    start_time = time.time()
    actual_timeout = timeout or ctx.config.timeout

    if ctx.config.runtime_type == RuntimeType.DOCKER:
        return _execute_docker_command(ctx, command, actual_timeout)
    elif ctx.config.runtime_type == RuntimeType.DOCKER_COMPOSE:
        return _execute_docker_command(ctx, command, actual_timeout)
    elif ctx.config.runtime_type == RuntimeType.LOCAL:
        return _execute_local_command(ctx, command, actual_timeout)
    else:
        raise ValueError(f"Unknown runtime type: {ctx.config.runtime_type}")


def _execute_docker_command(ctx: RuntimeContext, command: str, timeout: int) -> CommandResult:
    """Execute command in Docker container."""
    start_time = time.time()

    cmd = [
        "docker", "exec",
        "-w", ctx.working_dir,
        ctx.container_id,
        "sh", "-c", command
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout
        )
        duration = time.time() - start_time

        return CommandResult(
            stdout=result.stdout,
            stderr=result.stderr,
            exit_code=result.returncode,
            duration=duration
        )
    except subprocess.TimeoutExpired as e:
        duration = time.time() - start_time
        return CommandResult(
            stdout=e.stdout.decode() if e.stdout else "",
            stderr=f"Command timed out after {timeout} seconds",
            exit_code=-1,
            duration=duration
        )


def _execute_local_command(ctx: RuntimeContext, command: str, timeout: int) -> CommandResult:
    """Execute command locally."""
    start_time = time.time()

    # Build environment
    env = {**os.environ, **ctx.config.environment}

    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=ctx.working_dir,
            env=env
        )
        duration = time.time() - start_time

        return CommandResult(
            stdout=result.stdout,
            stderr=result.stderr,
            exit_code=result.returncode,
            duration=duration
        )
    except subprocess.TimeoutExpired as e:
        duration = time.time() - start_time
        return CommandResult(
            stdout=e.stdout.decode() if e.stdout else "",
            stderr=f"Command timed out after {timeout} seconds",
            exit_code=-1,
            duration=duration
        )


def copy_to_runtime(ctx: RuntimeContext, local_path: str, runtime_path: str) -> bool:
    """Copy file/directory to runtime environment.

    Args:
        ctx: Runtime context
        local_path: Source path on host
        runtime_path: Destination path in runtime

    Returns:
        True if successful

    Example:
        >>> copy_to_runtime(ctx, "./code.py", "/workspace/code.py")
    """
    if ctx.config.runtime_type == RuntimeType.DOCKER:
        cmd = ["docker", "cp", local_path, f"{ctx.container_id}:{runtime_path}"]
        result = subprocess.run(cmd, capture_output=True, timeout=30)
        return result.returncode == 0

    elif ctx.config.runtime_type == RuntimeType.DOCKER_COMPOSE:
        cmd = ["docker", "cp", local_path, f"{ctx.container_id}:{runtime_path}"]
        result = subprocess.run(cmd, capture_output=True, timeout=30)
        return result.returncode == 0

    elif ctx.config.runtime_type == RuntimeType.LOCAL:
        import shutil
        try:
            dest = Path(ctx.working_dir) / runtime_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            if Path(local_path).is_dir():
                shutil.copytree(local_path, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(local_path, dest)
            return True
        except Exception:
            return False

    return False


def copy_from_runtime(ctx: RuntimeContext, runtime_path: str, local_path: str) -> bool:
    """Copy file/directory from runtime environment.

    Args:
        ctx: Runtime context
        runtime_path: Source path in runtime
        local_path: Destination path on host

    Returns:
        True if successful

    Example:
        >>> copy_from_runtime(ctx, "/workspace/output.txt", "./output.txt")
    """
    if ctx.config.runtime_type == RuntimeType.DOCKER:
        cmd = ["docker", "cp", f"{ctx.container_id}:{runtime_path}", local_path]
        result = subprocess.run(cmd, capture_output=True, timeout=30)
        return result.returncode == 0

    elif ctx.config.runtime_type == RuntimeType.DOCKER_COMPOSE:
        cmd = ["docker", "cp", f"{ctx.container_id}:{runtime_path}", local_path]
        result = subprocess.run(cmd, capture_output=True, timeout=30)
        return result.returncode == 0

    elif ctx.config.runtime_type == RuntimeType.LOCAL:
        import shutil
        try:
            src = Path(ctx.working_dir) / runtime_path
            if src.is_dir():
                shutil.copytree(src, local_path, dirs_exist_ok=True)
            else:
                Path(local_path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, local_path)
            return True
        except Exception:
            return False

    return False


def write_file(ctx: RuntimeContext, path: str, content: str) -> bool:
    """Write content to a file in the runtime.

    Args:
        ctx: Runtime context
        path: File path in runtime
        content: File content

    Returns:
        True if successful

    Example:
        >>> write_file(ctx, "/workspace/test.py", "print('hello')")
    """
    # Write to temporary file first
    with tempfile.NamedTemporaryFile(mode='w', delete=False) as f:
        f.write(content)
        temp_path = f.name

    try:
        success = copy_to_runtime(ctx, temp_path, path)
        return success
    finally:
        os.unlink(temp_path)


def read_file(ctx: RuntimeContext, path: str) -> str | None:
    """Read content from a file in the runtime.

    Args:
        ctx: Runtime context
        path: File path in runtime

    Returns:
        File content or None if failed

    Example:
        >>> content = read_file(ctx, "/workspace/output.txt")
    """
    with tempfile.NamedTemporaryFile(mode='r', delete=False) as f:
        temp_path = f.name

    try:
        if copy_from_runtime(ctx, path, temp_path):
            with open(temp_path, 'r') as f:
                return f.read()
        return None
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
