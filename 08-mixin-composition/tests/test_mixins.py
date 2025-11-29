"""Tests for mixin composition."""

import pytest
from pathlib import Path

from rlenv_mixin_composition import (
    BaseEnv,
    Task,
    Observation,
    StepResult,
    DockerRuntimeMixin,
    JSONLDatasetMixin,
    GeneratedDatasetMixin,
    BinaryRewardMixin,
    TestBasedRewardMixin,
)


class TestRuntimeMixins:
    """Test runtime mixins."""

    def test_docker_runtime_mixin(self):
        """Test DockerRuntimeMixin configuration."""

        class TestEnv(BaseEnv, DockerRuntimeMixin):
            docker_image = "python:3.11"
            docker_memory = "2g"
            docker_cpu = 1.5

        env = TestEnv()
        task = Task(id="test", prompt="test prompt")

        config = env.get_runtime(task)

        assert config.image == "python:3.11"
        assert config.memory_limit == "2g"
        assert config.cpu_limit == 1.5


class TestDatasetMixins:
    """Test dataset mixins."""

    def test_generated_dataset_mixin(self):
        """Test GeneratedDatasetMixin."""

        class TestEnv(BaseEnv, GeneratedDatasetMixin):
            num_tasks = 5
            task_seed = 42

            def generate_task(self, index):
                return Task(
                    id=f"task_{index}",
                    prompt=f"Solve problem {index}",
                    metadata={"index": index}
                )

        env = TestEnv()
        tasks = list(env.get_dataset())

        assert len(tasks) == 5
        assert tasks[0].id == "task_0"
        assert tasks[4].id == "task_4"

    def test_jsonl_dataset_mixin(self, tmp_path):
        """Test JSONLDatasetMixin."""
        # Create temporary JSONL file
        jsonl_file = tmp_path / "test_tasks.jsonl"
        jsonl_file.write_text(
            '{"id": "task1", "prompt": "Test task 1"}\n'
            '{"id": "task2", "prompt": "Test task 2", "metadata": {"difficulty": 3}}\n'
        )

        class TestEnv(BaseEnv, JSONLDatasetMixin):
            dataset_path = str(jsonl_file)

        env = TestEnv()
        tasks = list(env.get_dataset())

        assert len(tasks) == 2
        assert tasks[0].id == "task1"
        assert tasks[1].metadata.get("difficulty") == 3


class TestScoringMixins:
    """Test scoring mixins."""

    def test_binary_reward_mixin(self):
        """Test BinaryRewardMixin."""

        class TestEnv(BaseEnv, BinaryRewardMixin):
            success_reward = 1.0
            failure_reward = 0.0

        env = TestEnv()
        task = Task(id="test", prompt="test")

        # Test success
        reward = env.compute_reward(task, "action", {"success": True})
        assert reward == 1.0

        # Test failure
        reward = env.compute_reward(task, "action", {"success": False})
        assert reward == 0.0

    def test_test_based_reward_mixin(self):
        """Test TestBasedRewardMixin."""

        class TestEnv(BaseEnv, TestBasedRewardMixin):
            test_pass_reward = 0.2
            all_tests_bonus = 0.5

        env = TestEnv()
        task = Task(id="test", prompt="test")

        # Test partial success
        result = {
            "tests_passed": 3,
            "tests_failed": 2,
            "total_tests": 5,
        }
        reward = env.compute_reward(task, "action", result)
        assert reward == 3 * 0.2 + 2 * (-0.05)  # 0.6 - 0.1 = 0.5

        # Test all passed
        result = {
            "tests_passed": 5,
            "tests_failed": 0,
            "total_tests": 5,
        }
        reward = env.compute_reward(task, "action", result)
        assert reward == 5 * 0.2 + 0.5  # All tests bonus


class TestMixinComposition:
    """Test composing multiple mixins."""

    def test_multiple_mixins(self, tmp_path):
        """Test environment with multiple mixins."""

        # Create test dataset
        jsonl_file = tmp_path / "tasks.jsonl"
        jsonl_file.write_text('{"id": "task1", "prompt": "Test"}\n')

        class CompleteEnv(
            BaseEnv,
            DockerRuntimeMixin,
            JSONLDatasetMixin,
            BinaryRewardMixin,
        ):
            name = "complete"
            docker_image = "python:3.11"
            dataset_path = str(jsonl_file)
            success_reward = 1.0

        env = CompleteEnv()

        # Test dataset loading
        tasks = list(env.get_dataset())
        assert len(tasks) == 1

        # Test runtime config
        config = env.get_runtime(tasks[0])
        assert config.image == "python:3.11"

        # Test reward computation
        reward = env.compute_reward(tasks[0], "action", {"success": True})
        assert reward == 1.0

    def test_mixin_order(self):
        """Test that mixin order doesn't break functionality."""

        class Env1(BaseEnv, DockerRuntimeMixin, GeneratedDatasetMixin):
            num_tasks = 3

            def generate_task(self, index):
                return Task(id=f"t{index}", prompt="test")

        class Env2(BaseEnv, GeneratedDatasetMixin, DockerRuntimeMixin):
            num_tasks = 3

            def generate_task(self, index):
                return Task(id=f"t{index}", prompt="test")

        # Both should work
        env1 = Env1()
        env2 = Env2()

        assert len(list(env1.get_dataset())) == 3
        assert len(list(env2.get_dataset())) == 3


class TestBaseEnv:
    """Test base environment class."""

    def test_base_env_initialization(self):
        """Test BaseEnv initialization."""
        env = BaseEnv()

        assert env.name == "base"
        assert env.max_turns == 10
        assert env._current_task is None

    def test_base_env_requires_mixins(self):
        """Test that BaseEnv requires mixins for functionality."""
        env = BaseEnv()

        with pytest.raises(NotImplementedError):
            env.get_runtime(Task(id="test", prompt="test"))

        with pytest.raises(NotImplementedError):
            list(env.get_dataset())

        with pytest.raises(NotImplementedError):
            env.step("action", None)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
