"""
Basic tests for the dataclass-based RL environment framework.

These tests verify core functionality without requiring Docker.
"""

import pytest
from pathlib import Path

from rlenv_dataclass_env import (
    Env,
    Task,
    Observation,
    StepResult,
    Trajectory,
    EpisodeRunner,
    simple_env,
    load_jsonl,
)


def test_task_creation():
    """Test creating a Task."""
    task = Task(
        id="test_1",
        prompt="Test prompt",
        metadata={"key": "value"}
    )
    assert task.id == "test_1"
    assert task.prompt == "Test prompt"
    assert task.metadata["key"] == "value"


def test_observation_creation():
    """Test creating an Observation."""
    obs = Observation(
        content="Test content",
        metadata={"key": "value"}
    )
    assert obs.content == "Test content"
    assert obs.metadata["key"] == "value"


def test_step_result_creation():
    """Test creating a StepResult."""
    result = StepResult(
        observation=Observation(content="Test"),
        reward=1.0,
        done=True,
        info={"step": 1}
    )
    assert result.observation.content == "Test"
    assert result.reward == 1.0
    assert result.done is True
    assert result.info["step"] == 1


def test_trajectory_creation():
    """Test creating and updating a Trajectory."""
    task = Task(id="test", prompt="Test")
    trajectory = Trajectory(task=task)

    assert len(trajectory) == 0
    assert trajectory.total_reward == 0.0

    # Add a step
    from rlenv_dataclass_env.types import Step
    step = Step(
        action="action_1",
        observation=Observation(content="result"),
        reward=0.5,
        done=False
    )
    trajectory.add_step(step)

    assert len(trajectory) == 1
    assert trajectory.total_reward == 0.5


def test_env_creation():
    """Test creating a basic Env."""
    def mock_runtime(task):
        from rlenv_dataclass_env import DockerRuntimeConfig
        return DockerRuntimeConfig(image="test:latest")

    def mock_reset(task, runtime):
        return Observation(content=task.prompt)

    def mock_step(action, runtime):
        return StepResult(
            observation=Observation(content=f"Executed: {action}"),
            reward=1.0,
            done=True
        )

    env = Env(
        name="test_env",
        max_turns=5,
        runtime_fn=mock_runtime,
        reset_fn=mock_reset,
        step_fn=mock_step
    )

    assert env.name == "test_env"
    assert env.max_turns == 5
    assert env.runtime_fn is not None
    assert env.reset_fn is not None
    assert env.step_fn is not None


def test_env_default_score():
    """Test Env default scoring function."""
    env = Env(name="test", max_turns=5)

    task = Task(id="test", prompt="Test")
    trajectory = Trajectory(task=task, total_reward=2.5)

    score = env.score_fn(trajectory)
    assert score == 2.5


def test_trajectory_serialization():
    """Test converting trajectory to dictionary."""
    task = Task(id="test", prompt="Test task")
    trajectory = Trajectory(task=task)

    from rlenv_dataclass_env.types import Step
    step = Step(
        action="test_action",
        observation=Observation(content="test_output"),
        reward=1.0,
        done=True
    )
    trajectory.add_step(step)

    data = trajectory.to_dict()

    assert data["task"]["id"] == "test"
    assert data["num_steps"] == 1
    assert data["total_reward"] == 1.0
    assert len(data["steps"]) == 1
    assert data["steps"][0]["action"] == "test_action"


def test_load_jsonl(tmp_path):
    """Test loading tasks from JSONL."""
    # Create temporary JSONL file
    jsonl_file = tmp_path / "test_tasks.jsonl"
    jsonl_file.write_text(
        '{"id": "t1", "prompt": "Task 1", "metadata": {"key": "val1"}}\n'
        '{"id": "t2", "prompt": "Task 2", "metadata": {"key": "val2"}}\n'
    )

    # Load tasks
    tasks = list(load_jsonl(str(jsonl_file)))

    assert len(tasks) == 2
    assert tasks[0].id == "t1"
    assert tasks[0].prompt == "Task 1"
    assert tasks[0].metadata["key"] == "val1"
    assert tasks[1].id == "t2"
    assert tasks[1].prompt == "Task 2"


def test_episode_config():
    """Test EpisodeConfig creation and validation."""
    from rlenv_dataclass_env.types import EpisodeConfig

    config = EpisodeConfig(max_turns=10, timeout=30)
    assert config.max_turns == 10
    assert config.timeout == 30

    # Test validation
    with pytest.raises(ValueError):
        EpisodeConfig(max_turns=-1)

    with pytest.raises(ValueError):
        EpisodeConfig(timeout=-1)


def test_batch_config():
    """Test BatchConfig creation and validation."""
    from rlenv_dataclass_env.types import BatchConfig

    config = BatchConfig(num_episodes=100, parallel=4)
    assert config.num_episodes == 100
    assert config.parallel == 4

    # Test validation
    with pytest.raises(ValueError):
        BatchConfig(num_episodes=-1)

    with pytest.raises(ValueError):
        BatchConfig(parallel=-1)


def test_mock_episode_run():
    """Test running a mock episode without Docker."""
    def mock_runtime(task):
        from rlenv_dataclass_env import DockerRuntimeConfig
        return DockerRuntimeConfig(image="mock:latest")

    def mock_reset(task, runtime):
        return Observation(content=task.prompt)

    def mock_step(action, runtime):
        # Simple mock that terminates after any action
        return StepResult(
            observation=Observation(content=f"Result: {action}"),
            reward=len(action) / 10.0,
            done=True
        )

    def simple_dataset():
        yield Task(id="test_1", prompt="Test task 1")

    env = Env(
        name="mock_env",
        max_turns=3,
        runtime_fn=mock_runtime,
        dataset_fn=simple_dataset,
        reset_fn=mock_reset,
        step_fn=mock_step
    )

    # Simple agent
    def agent(obs):
        return "test action"

    # Note: We can't actually run this without mocking the RuntimeManager
    # But we can verify the env is properly configured
    assert env.name == "mock_env"
    assert env.max_turns == 3
    assert env.dataset_fn is not None
    assert list(env.dataset_fn())[0].id == "test_1"


def test_service_config():
    """Test ServiceConfig creation and conversion."""
    from rlenv_dataclass_env.types import ServiceConfig

    config = ServiceConfig(
        image="nginx:latest",
        ports={"8080": 80},
        environment={"KEY": "value"},
        volumes=["/data:/data"]
    )

    compose_dict = config.to_compose_dict()

    assert compose_dict["image"] == "nginx:latest"
    assert "8080:80" in compose_dict["ports"]
    assert compose_dict["environment"] == {"KEY": "value"}
    assert "/data:/data" in compose_dict["volumes"]


def test_docker_compose_config():
    """Test DockerComposeRuntimeConfig."""
    from rlenv_dataclass_env.types import DockerComposeRuntimeConfig, ServiceConfig

    config = DockerComposeRuntimeConfig(
        services={
            "web": ServiceConfig(image="nginx:latest"),
            "db": ServiceConfig(image="postgres:15")
        },
        main_service="web"
    )

    compose_yaml = config.to_compose_yaml()

    assert compose_yaml["version"] == "3.8"
    assert "web" in compose_yaml["services"]
    assert "db" in compose_yaml["services"]
    assert compose_yaml["services"]["web"]["image"] == "nginx:latest"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
