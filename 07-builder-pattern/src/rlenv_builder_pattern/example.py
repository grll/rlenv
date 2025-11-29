"""Complete examples demonstrating the fluent builder API."""

import json
import requests
from typing import Iterator

from .builder import env
from .types import (
    Task,
    Observation,
    StepResult,
    Trajectory,
    RuntimeContext,
    DockerComposeRuntimeConfig,
    ServiceConfig
)


# Example 1: Simple code execution environment
def create_code_execution_env():
    """Create a simple code execution environment.

    This environment:
    - Uses a Python Docker container
    - Loads tasks from JSONL file
    - Uses Jinja2 template for prompts
    - Executes code via HTTP endpoint
    """
    code_env = (
        env("code_execution")
        .with_max_turns(5)
        .with_docker_runtime("python:3.11", ports=["8000:8000"])
        .with_jsonl_dataset("tasks.jsonl")
        .with_prompt_template("Solve: {{ task.prompt }}\n\nYou have {{ runtime.main_url }} available.")
        .with_http_step("/execute")
        .build()
    )
    return code_env


# Example 2: Complex multi-service web testing environment
def load_web_tasks() -> Iterator[Task]:
    """Load web testing tasks."""
    tasks = [
        Task(
            id="web_001",
            prompt="Test the login functionality",
            metadata={
                "app_image": "myapp:latest",
                "test_type": "integration"
            }
        ),
        Task(
            id="web_002",
            prompt="Verify API endpoints",
            metadata={
                "app_image": "myapp:latest",
                "test_type": "api"
            }
        )
    ]
    for task in tasks:
        yield task


def setup_database(task: Task, runtime: RuntimeContext) -> None:
    """Hook to set up database."""
    print(f"Setting up database for task {task.id}")
    # Run migrations, seed data, etc.
    if "db" in runtime.service_urls:
        print(f"Database available at {runtime.service_urls['db']}")


def collect_logs(task: Task, runtime: RuntimeContext) -> None:
    """Hook to collect logs after episode."""
    print(f"Collecting logs for task {task.id}")
    # Save logs, metrics, etc.


def web_interaction_step(action: str, runtime: RuntimeContext) -> StepResult:
    """Custom step function for web interactions."""
    try:
        # Parse action as JSON command
        cmd = json.loads(action)

        if cmd["type"] == "click":
            # Simulate click action
            result = requests.post(
                f"{runtime.main_url}/api/click",
                json={"selector": cmd["selector"]},
                timeout=10
            )
            result.raise_for_status()
            response = result.json()

        elif cmd["type"] == "input":
            # Simulate input action
            result = requests.post(
                f"{runtime.main_url}/api/input",
                json={"selector": cmd["selector"], "value": cmd["value"]},
                timeout=10
            )
            result.raise_for_status()
            response = result.json()

        elif cmd["type"] == "assert":
            # Verify assertion
            result = requests.get(
                f"{runtime.main_url}/api/assert",
                params={"condition": cmd["condition"]},
                timeout=10
            )
            result.raise_for_status()
            response = result.json()

        else:
            return StepResult(
                observation=Observation(content=f"Unknown action type: {cmd['type']}"),
                reward=0.0,
                done=False
            )

        return StepResult(
            observation=Observation(
                content=response.get("output", ""),
                metadata=response.get("metadata", {})
            ),
            reward=response.get("reward", 0.0),
            done=response.get("done", False),
            info=response.get("info", {})
        )

    except Exception as e:
        return StepResult(
            observation=Observation(content=f"Error: {str(e)}"),
            reward=-1.0,
            done=True,
            info={"error": str(e)}
        )


def calculate_test_coverage(trajectory: Trajectory) -> float:
    """Calculate test coverage score."""
    if not trajectory.turns:
        return 0.0

    # Count successful assertions
    successful_assertions = sum(
        1 for turn in trajectory.turns
        if turn.reward > 0
    )

    total_test_cases = len(trajectory.task.test_cases) or 1
    coverage = successful_assertions / total_test_cases

    return coverage


def create_web_testing_env():
    """Create a complex web testing environment.

    This environment:
    - Uses Docker Compose with multiple services
    - Dynamically configures services based on task metadata
    - Custom step function for web interactions
    - Custom scoring based on test coverage
    - Hooks for setup and cleanup
    """
    web_env = (
        env("web_testing")
        .with_max_turns(10)
        .with_dynamic_runtime(lambda task: DockerComposeRuntimeConfig(
            services={
                "app": ServiceConfig(
                    image=task.metadata.get("app_image", "nginx:latest"),
                    ports=["8080:80"]
                ),
                "db": ServiceConfig(
                    image="postgres:15",
                    environment={"POSTGRES_PASSWORD": "test"}
                ),
                "redis": ServiceConfig(
                    image="redis:7"
                )
            },
            main_service="app"
        ))
        .with_dataset(load_web_tasks)
        .with_reset(lambda t, r: Observation(
            content=f"Test the app at {r.main_url}\n\nTask: {t.prompt}",
            metadata={"services": r.service_urls}
        ))
        .with_step(web_interaction_step)
        .with_score(calculate_test_coverage)
        .on_ready(setup_database)
        .on_end(collect_logs)
        .build()
    )
    return web_env


# Example 3: API testing environment with custom step
def custom_step(action: str, runtime: RuntimeContext) -> StepResult:
    """Custom step function for API testing.

    Supports:
    - query: GET requests
    - mutate: POST requests
    - delete: DELETE requests
    """
    try:
        cmd = json.loads(action)

        if cmd["type"] == "query":
            result = requests.get(
                f"{runtime.main_url}/api/{cmd['endpoint']}",
                params=cmd.get("params", {}),
                timeout=10
            )
            result.raise_for_status()
            response = result.json()

        elif cmd["type"] == "mutate":
            result = requests.post(
                f"{runtime.main_url}/api/{cmd['endpoint']}",
                json=cmd.get("data", {}),
                timeout=10
            )
            result.raise_for_status()
            response = result.json()

        elif cmd["type"] == "delete":
            result = requests.delete(
                f"{runtime.main_url}/api/{cmd['endpoint']}",
                timeout=10
            )
            result.raise_for_status()
            response = result.json()

        else:
            return StepResult(
                observation=Observation(content=f"Unknown command: {cmd['type']}"),
                reward=0.0,
                done=False
            )

        # Check if response matches expected
        expected = cmd.get("expected")
        reward = 1.0 if expected and response.get("data") == expected else 0.0

        return StepResult(
            observation=Observation(
                content=json.dumps(response, indent=2),
                metadata={"status_code": result.status_code}
            ),
            reward=reward,
            done=cmd.get("done", False),
            info={"endpoint": cmd["endpoint"]}
        )

    except Exception as e:
        return StepResult(
            observation=Observation(content=f"Error: {str(e)}"),
            reward=-1.0,
            done=True,
            info={"error": str(e)}
        )


def load_api_scenarios() -> Iterator[Task]:
    """Load API testing scenarios."""
    scenarios = [
        Task(
            id="api_001",
            prompt="Test CRUD operations on /users endpoint",
            test_cases=[
                {"action": "create", "expected": {"status": "created"}},
                {"action": "read", "expected": {"status": "ok"}},
                {"action": "update", "expected": {"status": "updated"}},
                {"action": "delete", "expected": {"status": "deleted"}}
            ]
        ),
        Task(
            id="api_002",
            prompt="Test authentication flow",
            test_cases=[
                {"action": "login", "expected": {"token": ".*"}},
                {"action": "verify", "expected": {"valid": True}}
            ]
        )
    ]
    for scenario in scenarios:
        yield scenario


def api_reset(task: Task, runtime: RuntimeContext) -> Observation:
    """Reset function for API testing."""
    # Initialize API state
    try:
        requests.post(
            f"{runtime.main_url}/api/reset",
            json={"task_id": task.id},
            timeout=10
        )
    except Exception as e:
        print(f"Warning: Failed to reset API state: {e}")

    return Observation(
        content=f"API Testing Task: {task.prompt}\n\nEndpoint: {runtime.main_url}/api",
        metadata={"test_cases": task.test_cases}
    )


def create_api_testing_env():
    """Create API testing environment.

    This environment:
    - Uses Docker Compose from file
    - Custom step function for API operations
    - Custom reset to initialize API state
    """
    api_env = (
        env("api_testing")
        .with_compose_runtime("docker-compose.yml", main_service="api")
        .with_dataset(load_api_scenarios)
        .with_reset(api_reset)
        .with_step(custom_step)
        .build()
    )
    return api_env


# Example 4: Database testing environment
def create_database_env():
    """Create database testing environment.

    This environment tests database operations and queries.
    """
    def db_step(action: str, runtime: RuntimeContext) -> StepResult:
        """Execute SQL query."""
        try:
            result = requests.post(
                f"{runtime.main_url}/query",
                json={"sql": action},
                timeout=30
            )
            result.raise_for_status()
            data = result.json()

            return StepResult(
                observation=Observation(
                    content=json.dumps(data.get("rows", []), indent=2),
                    metadata={"row_count": data.get("row_count", 0)}
                ),
                reward=1.0 if data.get("success") else 0.0,
                done=False,
                info=data.get("info", {})
            )
        except Exception as e:
            return StepResult(
                observation=Observation(content=f"Query error: {str(e)}"),
                reward=-1.0,
                done=True
            )

    db_env = (
        env("database_testing")
        .with_max_turns(20)
        .with_docker_runtime(
            "postgres:15",
            environment={"POSTGRES_PASSWORD": "test"},
            ports=["5432:5432"]
        )
        .with_jsonl_dataset("db_tasks.jsonl")
        .with_prompt_template(
            "Database Query Task:\n{{ task.prompt }}\n\n"
            "Execute SQL queries to solve this task."
        )
        .with_step(db_step)
        .build()
    )
    return db_env


# Example 5: Minimal environment
def create_minimal_env():
    """Create minimal environment with bare essentials.

    Demonstrates the simplest possible configuration.
    """
    minimal_env = (
        env("minimal")
        .with_docker_runtime("ubuntu:22.04")
        .with_dataset(lambda: iter([
            Task(id="task_1", prompt="Echo hello"),
            Task(id="task_2", prompt="Echo world")
        ]))
        .with_reset(lambda t, r: Observation(content=t.prompt))
        .with_step(lambda a, r: StepResult(
            observation=Observation(content=f"Executed: {a}"),
            reward=1.0,
            done=True
        ))
        .build()
    )
    return minimal_env


if __name__ == "__main__":
    # Demonstrate creating various environments
    print("Creating example environments...")

    print("\n1. Code Execution Environment")
    code_env = create_code_execution_env()
    print(f"   Name: {code_env.name}")
    print(f"   Max turns: {code_env.max_turns}")

    print("\n2. Web Testing Environment")
    web_env = create_web_testing_env()
    print(f"   Name: {web_env.name}")
    print(f"   Max turns: {web_env.max_turns}")
    print(f"   Hooks: {list(web_env.hooks.keys())}")

    print("\n3. API Testing Environment")
    api_env = create_api_testing_env()
    print(f"   Name: {api_env.name}")

    print("\n4. Database Environment")
    db_env = create_database_env()
    print(f"   Name: {db_env.name}")

    print("\n5. Minimal Environment")
    minimal_env = create_minimal_env()
    print(f"   Name: {minimal_env.name}")

    print("\n✓ All environments created successfully!")
