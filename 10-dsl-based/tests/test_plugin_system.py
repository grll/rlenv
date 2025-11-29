"""Tests for the plugin-based RL environment framework."""

import pytest
from pathlib import Path
import tempfile
import json

from rlenv_plugin_system import (
    Env,
    Task,
    Observation,
    StepResult,
    Trajectory,
    RuntimeType,
    PluginRegistry,
)
from rlenv_plugin_system.plugins import (
    MockPlugin,
    InMemoryDatasetPlugin,
    DictDatasetPlugin,
    BashStepPlugin,
    CustomStepPlugin,
    FinalRewardScoringPlugin,
    AverageRewardScoringPlugin,
    SuccessScoringPlugin,
    LoggingMiddleware,
    MetricsMiddleware,
    TimeoutMiddleware,
    RetryMiddleware,
)


class TestBasicEnvironment:
    """Test basic environment functionality."""

    def test_env_creation(self):
        """Test creating a basic environment."""
        env = Env("test_env", max_turns=5)
        assert env.name == "test_env"
        assert env.max_turns == 5

    def test_env_with_plugins(self):
        """Test environment with plugins."""
        tasks = [Task(id="1", prompt="test")]

        env = (
            Env("test")
            .use(MockPlugin())
            .use(InMemoryDatasetPlugin(tasks))
            .use(BashStepPlugin())
        )

        assert env._runtime_plugin is not None
        assert env._dataset_plugin is not None
        assert env._step_plugin is not None

    def test_env_reset(self):
        """Test environment reset."""
        task = Task(id="1", prompt="Hello")
        tasks = [task]

        env = (
            Env("test")
            .use(MockPlugin())
            .use(InMemoryDatasetPlugin(tasks))
            .use(BashStepPlugin())
        )

        obs = env.reset()
        assert obs.text == "Hello"
        assert obs.turn == 0
        assert env._current_task == task

    def test_env_step(self):
        """Test environment step."""
        tasks = [Task(id="1", prompt="test")]

        env = (
            Env("test")
            .use(MockPlugin())
            .use(InMemoryDatasetPlugin(tasks))
            .use(BashStepPlugin())
        )

        env.reset()
        result = env.step("echo hello")

        assert isinstance(result, StepResult)
        assert result.observation.turn == 1

    def test_env_close(self):
        """Test environment cleanup."""
        tasks = [Task(id="1", prompt="test")]

        env = (
            Env("test")
            .use(MockPlugin())
            .use(InMemoryDatasetPlugin(tasks))
            .use(BashStepPlugin())
        )

        env.reset()
        env.close()

        assert env._current_runtime is None
        assert env._current_task is None


class TestDatasetPlugins:
    """Test dataset plugins."""

    def test_in_memory_dataset(self):
        """Test in-memory dataset plugin."""
        tasks = [
            Task(id="1", prompt="task 1"),
            Task(id="2", prompt="task 2"),
        ]

        plugin = InMemoryDatasetPlugin(tasks)
        plugin.setup(None)

        assert plugin.get_task_count() == 2

        loaded_tasks = list(plugin.get_dataset())
        assert len(loaded_tasks) == 2
        assert loaded_tasks[0].id == "1"
        assert loaded_tasks[1].id == "2"

    def test_dict_dataset(self):
        """Test dict dataset plugin."""
        task_dicts = [
            {"id": "1", "prompt": "task 1", "metadata": {"key": "value"}},
            {"id": "2", "prompt": "task 2"},
        ]

        plugin = DictDatasetPlugin(task_dicts)
        plugin.setup(None)

        assert plugin.get_task_count() == 2

        tasks = list(plugin.get_dataset())
        assert tasks[0].metadata["key"] == "value"

    def test_jsonl_dataset(self):
        """Test JSONL dataset plugin."""
        # Create temporary JSONL file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write(json.dumps({"id": "1", "prompt": "task 1"}) + "\n")
            f.write(json.dumps({"id": "2", "prompt": "task 2"}) + "\n")
            temp_file = f.name

        try:
            from rlenv_plugin_system.plugins import JSONLDatasetPlugin
            plugin = JSONLDatasetPlugin(temp_file)
            plugin.setup(None)

            assert plugin.get_task_count() == 2

            tasks = list(plugin.get_dataset())
            assert len(tasks) == 2
        finally:
            Path(temp_file).unlink()


class TestStepPlugins:
    """Test step plugins."""

    def test_bash_step_plugin(self):
        """Test bash step plugin."""
        plugin = BashStepPlugin()

        from rlenv_plugin_system.runtime import MockRuntimeContext
        from rlenv_plugin_system.types import RuntimeConfig

        runtime = MockRuntimeContext(RuntimeConfig(runtime_type=RuntimeType.MOCK))
        runtime.start()

        result = plugin.step("echo hello", runtime)

        assert isinstance(result, StepResult)
        assert result.reward >= 0

    def test_custom_step_plugin(self):
        """Test custom step plugin."""
        def custom_step(action, runtime):
            return StepResult(
                observation=Observation(text=f"Custom: {action}"),
                reward=1.0,
                done=True
            )

        plugin = CustomStepPlugin(custom_step)

        from rlenv_plugin_system.runtime import MockRuntimeContext
        from rlenv_plugin_system.types import RuntimeConfig

        runtime = MockRuntimeContext(RuntimeConfig(runtime_type=RuntimeType.MOCK))

        result = plugin.step("test", runtime)

        assert result.observation.text == "Custom: test"
        assert result.reward == 1.0
        assert result.done is True


class TestScoringPlugins:
    """Test scoring plugins."""

    def test_final_reward_scoring(self):
        """Test final reward scoring."""
        plugin = FinalRewardScoringPlugin()

        trajectory = Trajectory(task=Task(id="1", prompt="test"))
        trajectory.add_step("action1", StepResult(
            observation=Observation(text="obs1"),
            reward=0.5,
            done=False
        ))
        trajectory.add_step("action2", StepResult(
            observation=Observation(text="obs2"),
            reward=1.0,
            done=True
        ))

        score = plugin.score(trajectory)
        assert score == 1.0

    def test_average_reward_scoring(self):
        """Test average reward scoring."""
        plugin = AverageRewardScoringPlugin()

        trajectory = Trajectory(task=Task(id="1", prompt="test"))
        trajectory.add_step("action1", StepResult(
            observation=Observation(text="obs1"),
            reward=0.5,
            done=False
        ))
        trajectory.add_step("action2", StepResult(
            observation=Observation(text="obs2"),
            reward=1.0,
            done=True
        ))

        score = plugin.score(trajectory)
        assert score == 0.75  # (0.5 + 1.0) / 2

    def test_success_scoring(self):
        """Test success-based scoring."""
        plugin = SuccessScoringPlugin(success_score=1.0, failure_score=0.0)

        # Successful trajectory
        trajectory1 = Trajectory(task=Task(id="1", prompt="test"))
        trajectory1.add_step("action", StepResult(
            observation=Observation(text="obs"),
            reward=1.0,
            done=True
        ))

        assert plugin.score(trajectory1) == 1.0

        # Failed trajectory
        trajectory2 = Trajectory(task=Task(id="2", prompt="test"))
        trajectory2.add_step("action", StepResult(
            observation=Observation(text="obs"),
            reward=0.0,
            done=True
        ))

        assert plugin.score(trajectory2) == 0.0


class TestMiddleware:
    """Test middleware plugins."""

    def test_logging_middleware(self):
        """Test logging middleware."""
        import logging
        middleware = LoggingMiddleware(level=logging.INFO)

        task = Task(id="1", prompt="test")
        from rlenv_plugin_system.runtime import MockRuntimeContext
        from rlenv_plugin_system.types import RuntimeConfig

        runtime = MockRuntimeContext(RuntimeConfig(runtime_type=RuntimeType.MOCK))

        # Test before/after hooks
        middleware.before_reset(task, runtime)

        obs = Observation(text="test")
        obs_after = middleware.after_reset(task, runtime, obs)
        assert obs_after.text == "test"

        action = "echo hello"
        action_after = middleware.before_step(action, runtime)
        assert action_after == action

    def test_metrics_middleware(self):
        """Test metrics middleware."""
        metrics = {}
        middleware = MetricsMiddleware(metrics_dict=metrics)
        middleware.setup(None)

        assert metrics["episodes"] == 0
        assert metrics["total_steps"] == 0

        # Simulate step
        from rlenv_plugin_system.runtime import MockRuntimeContext
        from rlenv_plugin_system.types import RuntimeConfig

        runtime = MockRuntimeContext(RuntimeConfig(runtime_type=RuntimeType.MOCK))

        middleware.before_step("action", runtime)
        result = StepResult(
            observation=Observation(text="obs"),
            reward=1.0,
            done=True
        )
        middleware.after_step("action", runtime, result)

        assert metrics["total_steps"] == 1
        assert metrics["total_reward"] == 1.0

    def test_timeout_middleware(self):
        """Test timeout middleware."""
        middleware = TimeoutMiddleware(seconds=1.0)
        middleware.setup(None)

        from rlenv_plugin_system.runtime import MockRuntimeContext
        from rlenv_plugin_system.types import RuntimeConfig

        runtime = MockRuntimeContext(RuntimeConfig(runtime_type=RuntimeType.MOCK))

        # Fast step - should not timeout
        middleware.before_step("action", runtime)
        result = StepResult(
            observation=Observation(text="obs"),
            reward=1.0,
            done=False
        )
        result_after = middleware.after_step("action", runtime, result)

        assert "step_duration" in result_after.info
        assert result_after.done is False  # Should not timeout


class TestTrajectory:
    """Test trajectory functionality."""

    def test_trajectory_creation(self):
        """Test creating a trajectory."""
        task = Task(id="1", prompt="test")
        trajectory = Trajectory(task=task)

        assert trajectory.task == task
        assert len(trajectory.steps) == 0
        assert trajectory.total_reward == 0.0

    def test_trajectory_add_step(self):
        """Test adding steps to trajectory."""
        task = Task(id="1", prompt="test")
        trajectory = Trajectory(task=task)

        result1 = StepResult(
            observation=Observation(text="obs1"),
            reward=0.5,
            done=False
        )
        trajectory.add_step("action1", result1)

        assert len(trajectory.steps) == 1
        assert trajectory.total_reward == 0.5

        result2 = StepResult(
            observation=Observation(text="obs2"),
            reward=1.0,
            done=True
        )
        trajectory.add_step("action2", result2)

        assert len(trajectory.steps) == 2
        assert trajectory.total_reward == 1.5
        assert trajectory.success is True


class TestRollout:
    """Test environment rollout."""

    def test_simple_rollout(self):
        """Test simple environment rollout."""
        tasks = [Task(id="1", prompt="test")]

        env = (
            Env("test", max_turns=3)
            .use(MockPlugin())
            .use(InMemoryDatasetPlugin(tasks))
            .use(BashStepPlugin())
            .use(FinalRewardScoringPlugin())
        )

        def agent(obs: Observation) -> str:
            if obs.turn == 0:
                return "echo hello"
            return "exit"

        trajectory = env.rollout(agent_fn=agent)

        assert isinstance(trajectory, Trajectory)
        assert len(trajectory.steps) > 0

    def test_max_turns(self):
        """Test max turns limit."""
        tasks = [Task(id="1", prompt="test")]

        env = (
            Env("test", max_turns=2)
            .use(MockPlugin())
            .use(InMemoryDatasetPlugin(tasks))
            .use(BashStepPlugin())
        )

        def agent(obs: Observation) -> str:
            return "echo hello"  # Never returns exit

        trajectory = env.rollout(agent_fn=agent)

        # Should stop at max_turns
        assert len(trajectory.steps) <= 2


class TestPluginRegistry:
    """Test plugin registry."""

    def test_plugin_registration(self):
        """Test plugin registration."""
        # Check that built-in plugins are registered
        assert "mock" in PluginRegistry.list_plugins()
        assert "bash_step" in PluginRegistry.list_plugins()
        assert "logging" in PluginRegistry.list_plugins()

    def test_get_plugin(self):
        """Test getting plugin from registry."""
        plugin_cls = PluginRegistry.get("mock")
        assert plugin_cls == MockPlugin

    def test_create_plugin(self):
        """Test creating plugin instance."""
        plugin = PluginRegistry.create("mock")
        assert isinstance(plugin, MockPlugin)


class TestEndToEnd:
    """End-to-end integration tests."""

    def test_complete_workflow(self):
        """Test complete workflow from setup to trajectory collection."""
        # Create tasks
        tasks = [
            Task(id="1", prompt="echo 'test 1'"),
            Task(id="2", prompt="echo 'test 2'"),
        ]

        # Setup environment
        metrics = {}
        env = (
            Env("e2e_test", max_turns=5)
            .use(MockPlugin())
            .use(InMemoryDatasetPlugin(tasks))
            .use(BashStepPlugin())
            .use(FinalRewardScoringPlugin())
            .use(LoggingMiddleware())
            .use(MetricsMiddleware(metrics_dict=metrics))
        )

        # Define agent
        def agent(obs: Observation) -> str:
            if obs.turn == 0:
                return obs.text
            return "exit"

        # Collect trajectories
        trajectories = list(env.collect_trajectories(num_episodes=2, agent_fn=agent))

        # Verify results
        assert len(trajectories) == 2
        assert metrics["episodes"] == 2
        assert metrics["total_steps"] > 0

        for traj in trajectories:
            assert traj.task.id in ["1", "2"]
            assert len(traj.steps) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
