"""Tests for protocol-based environment framework."""

import pytest
from typing import Iterator

from rlenv_protocol_based import (
    Environment,
    Task,
    Observation,
    StepResult,
    Trajectory,
    RuntimeContext,
    LocalRuntimeConfig,
    validate_environment,
    get_protocol_info,
    ProtocolValidationError,
)
from rlenv_protocol_based.example import BashEnv, WebTestEnv, SimpleDockerEnv


class TestProtocolCompliance:
    """Test that example environments implement protocols correctly."""

    def test_bash_env_implements_environment(self):
        """BashEnv should implement Environment protocol."""
        env = BashEnv()
        assert isinstance(env, Environment)

    def test_web_test_env_implements_environment(self):
        """WebTestEnv should implement Environment protocol."""
        env = WebTestEnv()
        assert isinstance(env, Environment)

    def test_simple_docker_env_implements_environment(self):
        """SimpleDockerEnv should implement Environment protocol."""
        env = SimpleDockerEnv()
        assert isinstance(env, Environment)

    def test_validate_environment_passes(self):
        """validate_environment should pass for valid environments."""
        env = BashEnv()
        validate_environment(env)  # Should not raise

    def test_get_protocol_info(self):
        """get_protocol_info should return correct information."""
        env = BashEnv()
        info = get_protocol_info(env)

        assert info["class_name"] == "BashEnv"
        assert info["implements"]["Environment"] is True
        assert info["implements"]["RuntimeProvider"] is True
        assert info["implements"]["DatasetProvider"] is True
        assert info["implements"]["Resettable"] is True
        assert info["implements"]["Steppable"] is True
        assert info["implements"]["Scorable"] is True
        assert info["attributes"]["name"] is True
        assert info["attributes"]["max_turns"] is True


class TestInvalidEnvironment:
    """Test validation of invalid environment implementations."""

    def test_missing_name_attribute(self):
        """Environment missing 'name' should fail validation."""

        class InvalidEnv:
            max_turns = 10

            def get_runtime(self, task): ...
            def get_dataset(self): ...
            def reset(self, task, runtime): ...
            def step(self, action, runtime): ...
            def score(self, trajectory): ...

        env = InvalidEnv()

        with pytest.raises(ProtocolValidationError, match="name"):
            validate_environment(env)

    def test_missing_method(self):
        """Environment missing a required method should fail validation."""

        class InvalidEnv:
            name = "invalid"
            max_turns = 10

            def get_runtime(self, task): ...
            def get_dataset(self): ...
            def reset(self, task, runtime): ...
            # Missing step method!
            def score(self, trajectory): ...

        env = InvalidEnv()

        with pytest.raises(ProtocolValidationError, match="step"):
            validate_environment(env)


class TestMinimalEnvironment:
    """Test that a minimal environment implementation works."""

    def test_minimal_environment(self):
        """Test creating a minimal environment from scratch."""

        class MinimalEnv:
            name = "minimal"
            max_turns = 5

            def get_runtime(self, task: Task):
                return LocalRuntimeConfig(working_dir="/tmp")

            def get_dataset(self) -> Iterator[Task]:
                return iter([Task(id="test", description="Test task")])

            def reset(self, task: Task, runtime: RuntimeContext) -> Observation:
                return Observation(output="Ready", done=False)

            def step(self, action: str, runtime: RuntimeContext) -> StepResult:
                obs = Observation(output="Done", done=True)
                return StepResult(observation=obs, reward=1.0, done=True)

            def score(self, trajectory: Trajectory) -> float:
                return 1.0

        env = MinimalEnv()

        # Should implement Environment protocol
        assert isinstance(env, Environment)

        # Should pass validation
        validate_environment(env)

        # Should have correct attributes
        assert env.name == "minimal"
        assert env.max_turns == 5


class TestEnvironmentAttributes:
    """Test environment attributes."""

    def test_bash_env_attributes(self):
        """BashEnv should have correct attributes."""
        env = BashEnv()
        assert env.name == "bash_env"
        assert env.max_turns == 5

    def test_web_test_env_attributes(self):
        """WebTestEnv should have correct attributes."""
        env = WebTestEnv()
        assert env.name == "web_test"
        assert env.max_turns == 10

    def test_simple_docker_env_attributes(self):
        """SimpleDockerEnv should have correct attributes."""
        env = SimpleDockerEnv()
        assert env.name == "simple_docker"
        assert env.max_turns == 8


class TestDatasetProvider:
    """Test DatasetProvider protocol."""

    def test_bash_env_dataset(self):
        """BashEnv should provide a dataset."""
        env = BashEnv()
        dataset = list(env.get_dataset())

        assert len(dataset) == 2
        assert all(isinstance(task, Task) for task in dataset)
        assert dataset[0].id == "list_files"
        assert dataset[1].id == "show_date"

    def test_web_test_env_dataset(self):
        """WebTestEnv should provide a dataset."""
        env = WebTestEnv()
        dataset = list(env.get_dataset())

        assert len(dataset) == 2
        assert all(isinstance(task, Task) for task in dataset)


class TestRuntimeProvider:
    """Test RuntimeProvider protocol."""

    def test_bash_env_runtime(self):
        """BashEnv should provide local runtime."""
        env = BashEnv()
        task = Task(id="test", description="Test")

        runtime_config = env.get_runtime(task)

        assert isinstance(runtime_config, LocalRuntimeConfig)
        assert runtime_config.working_dir == "/tmp"

    def test_web_test_env_runtime(self):
        """WebTestEnv should provide Docker Compose runtime."""
        env = WebTestEnv()
        task = Task(
            id="test",
            description="Test",
            metadata={"app_image": "nginx:alpine", "db_image": "postgres:15"}
        )

        runtime_config = env.get_runtime(task)

        from rlenv_protocol_based import DockerComposeRuntimeConfig
        assert isinstance(runtime_config, DockerComposeRuntimeConfig)
        assert "app" in runtime_config.services
        assert "db" in runtime_config.services


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
