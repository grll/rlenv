"""
Complete examples of RL environments using the dataclass-based framework.

This module demonstrates various ways to create environments:
1. Simple one-liner environments
2. Custom environments with specific logic
3. Dynamic environments with per-task configurations
4. Complex multi-service environments
"""

from dataclasses import dataclass
from typing import Iterator

from .env import Env, simple_env, compose_env, dynamic_env, custom_env
from .types import (
    Task,
    Observation,
    StepResult,
    DockerRuntimeConfig,
    DockerComposeRuntimeConfig,
    ServiceConfig,
    RuntimeContext,
    Trajectory
)
from .shortcuts import (
    load_jsonl,
    http_step,
    docker_runtime,
    dynamic_docker_runtime,
    binary_score
)
from .runner import EpisodeRunner
from .server import create_server


# ============================================================================
# Example 1: Simple One-Liner Environment
# ============================================================================

def example_simple_env():
    """
    Simplest possible environment - one function call.

    This creates a basic environment with:
    - Single Docker container
    - JSONL dataset
    - HTTP API for stepping
    """
    env = simple_env(
        name="python_code",
        image="python:3.11",
        dataset_path="tasks.jsonl",
        step_endpoint="/execute"
    )
    return env


# ============================================================================
# Example 2: Web Scraping Environment
# ============================================================================

def example_web_scraping_env():
    """
    Environment for web scraping tasks.

    Uses a custom browser container with Selenium.
    """
    env = simple_env(
        name="web_scraping",
        image="selenium/standalone-chrome:latest",
        dataset_path="scraping_tasks.jsonl",
        step_endpoint="/scrape",
        ports={"4444": 4444},
        environment={
            "SE_NODE_MAX_SESSIONS": "5",
            "SE_NODE_SESSION_TIMEOUT": "300"
        }
    )
    return env


# ============================================================================
# Example 3: Dynamic Python Version Environment
# ============================================================================

def example_dynamic_python_env():
    """
    Environment where each task can specify a different Python version.

    Task metadata should include: {"python_version": "3.11"}
    """
    env = dynamic_env(
        name="python_versions",
        runtime_fn=dynamic_docker_runtime(
            image_template="python:{python_version}",
            ports={"8000": 8000}
        ),
        dataset_path="python_tasks.jsonl",
        step_endpoint="/execute"
    )
    return env


# ============================================================================
# Example 4: ML Pipeline Environment (Docker Compose)
# ============================================================================

@dataclass
class MLPipelineEnv(Env):
    """
    ML pipeline environment with Jupyter and MLflow.

    This demonstrates how to create a custom Env subclass
    with specialized behavior.
    """

    name: str = "ml_pipeline"
    max_turns: int = 3
    timeout: int = 60

    def __post_init__(self):
        self.runtime_fn = self._get_runtime
        self.dataset_fn = self._load_dataset
        self.reset_fn = self._reset
        self.step_fn = self._step
        self.score_fn = self._score
        super().__post_init__()

    def _get_runtime(self, task: Task) -> DockerComposeRuntimeConfig:
        """Create Docker Compose runtime with Jupyter and MLflow."""
        return DockerComposeRuntimeConfig(
            services={
                "jupyter": ServiceConfig(
                    image="jupyter/scipy-notebook:latest",
                    ports={"8888": 8888},
                    environment={
                        "JUPYTER_ENABLE_LAB": "yes",
                        "GRANT_SUDO": "yes"
                    },
                    volumes=["./notebooks:/home/jovyan/work"]
                ),
                "mlflow": ServiceConfig(
                    image="ghcr.io/mlflow/mlflow:latest",
                    ports={"5000": 5000},
                    command="mlflow server --host 0.0.0.0 --port 5000",
                    depends_on=["jupyter"]
                )
            },
            main_service="jupyter"
        )

    def _load_dataset(self) -> Iterator[Task]:
        """Load ML tasks from JSONL."""
        return load_jsonl("ml_tasks.jsonl")

    def _reset(self, task: Task, runtime: RuntimeContext) -> Observation:
        """Reset with task description."""
        return Observation(
            content=f"ML Task: {task.prompt}\nJupyter: {runtime.main_url}\nMLflow: {runtime.service_urls.get('mlflow', 'N/A')}"
        )

    def _step(self, action: str, runtime: RuntimeContext) -> StepResult:
        """Execute action in Jupyter."""
        return http_step(runtime.main_url, "/api/execute", action)

    def _score(self, trajectory: Trajectory) -> float:
        """Score based on ML metrics in final step."""
        if not trajectory.steps:
            return 0.0

        final_info = trajectory.steps[-1].info
        accuracy = final_info.get("accuracy", 0.0)
        f1_score = final_info.get("f1_score", 0.0)

        return (accuracy + f1_score) / 2


# ============================================================================
# Example 5: Database Environment
# ============================================================================

def example_database_env():
    """
    Environment for SQL query tasks.

    Uses PostgreSQL database with a query interface.
    """
    from .shortcuts import compose_runtime

    def get_runtime(task: Task) -> DockerComposeRuntimeConfig:
        return DockerComposeRuntimeConfig(
            services={
                "postgres": ServiceConfig(
                    image="postgres:15",
                    ports={"5432": 5432},
                    environment={
                        "POSTGRES_PASSWORD": "password",
                        "POSTGRES_DB": task.metadata.get("database", "testdb")
                    }
                ),
                "api": ServiceConfig(
                    image="postgrest/postgrest:latest",
                    ports={"3000": 3000},
                    environment={
                        "PGRST_DB_URI": "postgres://postgres:password@postgres:5432/testdb",
                        "PGRST_DB_ANON_ROLE": "postgres"
                    },
                    depends_on=["postgres"]
                )
            },
            main_service="api"
        )

    env = Env(
        name="sql_database",
        max_turns=5,
        timeout=30,
        runtime_fn=get_runtime,
        dataset_fn=lambda: load_jsonl("sql_tasks.jsonl"),
        reset_fn=lambda t, r: Observation(content=t.prompt),
        step_fn=lambda a, r: http_step(r.main_url, "/rpc/execute_query", a)
    )

    return env


# ============================================================================
# Example 6: Code Review Environment
# ============================================================================

def example_code_review_env():
    """
    Environment for code review tasks.

    Includes linting, testing, and static analysis.
    """
    def get_runtime(task: Task) -> DockerComposeRuntimeConfig:
        language = task.metadata.get("language", "python")

        if language == "python":
            image = "python:3.11"
        elif language == "javascript":
            image = "node:18"
        elif language == "java":
            image = "openjdk:17"
        else:
            image = "ubuntu:22.04"

        return DockerComposeRuntimeConfig(
            services={
                "code": ServiceConfig(
                    image=image,
                    ports={"8000": 8000},
                    volumes=["./code:/workspace"],
                    command="python -m http.server 8000"
                ),
                "linter": ServiceConfig(
                    image="koalaman/shellcheck:latest" if language == "bash" else image,
                    depends_on=["code"]
                )
            },
            main_service="code"
        )

    env = Env(
        name="code_review",
        max_turns=10,
        runtime_fn=get_runtime,
        dataset_fn=lambda: load_jsonl("code_review_tasks.jsonl"),
        reset_fn=lambda t, r: Observation(content=f"Review this code:\n{t.prompt}"),
        step_fn=lambda a, r: http_step(r.main_url, "/review", a),
        score_fn=binary_score
    )

    return env


# ============================================================================
# Example 7: Custom Agent with Hooks
# ============================================================================

def example_env_with_hooks():
    """
    Environment with lifecycle hooks for monitoring and logging.
    """
    def on_ready(task: Task, runtime: RuntimeContext):
        """Called when runtime is ready."""
        print(f"Runtime ready for task {task.id}")
        print(f"Main URL: {runtime.main_url}")

    def on_end(trajectory: Trajectory, runtime: RuntimeContext):
        """Called when episode ends."""
        print(f"Episode ended for task {trajectory.task.id}")
        print(f"Total reward: {trajectory.total_reward}")
        print(f"Steps: {len(trajectory.steps)}")

    def on_error(error: Exception, runtime: RuntimeContext):
        """Called on error."""
        print(f"Error in runtime {runtime.runtime_id}: {error}")

    env = Env(
        name="monitored_env",
        max_turns=10,
        runtime_fn=docker_runtime("python:3.11", ports={"8000": 8000}),
        dataset_fn=lambda: load_jsonl("tasks.jsonl"),
        reset_fn=lambda t, r: Observation(content=t.prompt),
        step_fn=lambda a, r: http_step(r.main_url, "/step", a),
        on_ready=on_ready,
        on_end=on_end,
        on_error=on_error
    )

    return env


# ============================================================================
# Example 8: Full Usage Example
# ============================================================================

def full_usage_example():
    """
    Complete example of creating and running an environment.
    """
    # 1. Create environment
    env = simple_env(
        name="demo_env",
        image="python:3.11",
        dataset_path="demo_tasks.jsonl",
        step_endpoint="/execute"
    )

    # 2. Define agent
    def my_agent(observation: Observation) -> str:
        """Simple agent that echoes observation."""
        return f"echo '{observation.content}'"

    # 3. Run single episode
    runner = EpisodeRunner(env)

    task = Task(
        id="demo_task_1",
        prompt="Print 'Hello, World!'",
        metadata={}
    )

    trajectory = runner.run_episode(task, my_agent)
    print(f"Reward: {trajectory.total_reward}")
    print(f"Steps: {len(trajectory.steps)}")

    # 4. Run batch
    trajectories = runner.run_batch(my_agent)
    success_rate = sum(t.success for t in trajectories) / len(trajectories)
    print(f"Success rate: {success_rate:.2%}")

    # 5. Serve via API
    server = create_server(env, port=8000)
    # server.run()  # Uncomment to start server


# ============================================================================
# Example 9: Testing Environment
# ============================================================================

def create_test_env() -> Env:
    """
    Create a simple test environment that doesn't require Docker.

    Useful for testing the framework without containers.
    """
    def mock_runtime(task: Task) -> DockerRuntimeConfig:
        return DockerRuntimeConfig(image="mock:latest")

    def mock_reset(task: Task, runtime: RuntimeContext) -> Observation:
        return Observation(content=task.prompt)

    def mock_step(action: str, runtime: RuntimeContext) -> StepResult:
        # Simple mock: return reward based on action length
        reward = len(action) / 100.0
        done = len(action) > 50

        return StepResult(
            observation=Observation(content=f"Executed: {action}"),
            reward=reward,
            done=done,
            info={"action_length": len(action)}
        )

    env = Env(
        name="test_env",
        max_turns=5,
        runtime_fn=mock_runtime,
        dataset_fn=lambda: [
            Task(id="test_1", prompt="Task 1"),
            Task(id="test_2", prompt="Task 2")
        ],
        reset_fn=mock_reset,
        step_fn=mock_step
    )

    return env


# ============================================================================
# Main Demo
# ============================================================================

def main():
    """Run example demonstrations."""
    print("=" * 80)
    print("RL Environment Framework - Dataclass-Based Examples")
    print("=" * 80)

    # Example 1: Simple environment
    print("\n1. Simple Environment")
    env1 = example_simple_env()
    print(f"Created: {env1}")

    # Example 2: Dynamic environment
    print("\n2. Dynamic Python Environment")
    env2 = example_dynamic_python_env()
    print(f"Created: {env2}")

    # Example 3: ML Pipeline
    print("\n3. ML Pipeline Environment")
    env3 = MLPipelineEnv()
    print(f"Created: {env3}")

    # Example 4: Test environment (no Docker)
    print("\n4. Test Environment (No Docker)")
    test_env = create_test_env()

    from .runner import simple_agent
    runner = EpisodeRunner(test_env)

    # Create a mock RuntimeContext
    from .types import RuntimeContext
    mock_context = RuntimeContext(
        runtime_id="test",
        task=Task(id="test", prompt="Test"),
        config=None,
        main_url="http://localhost:8000"
    )

    task = Task(id="demo", prompt="Demo task")

    # Since we're using a mock, we'll manually run the loop
    print(f"Running test episode for task: {task.id}")
    print(f"Task prompt: {task.prompt}")

    print("\n" + "=" * 80)
    print("Examples created successfully!")
    print("To run these environments, provide appropriate task datasets.")
    print("=" * 80)


if __name__ == "__main__":
    main()
