"""Tests for decorator functionality."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rlenv_decorator_based.decorators import (
    env,
    runtime,
    dataset,
    reset,
    step,
    score,
    on_ready,
    on_end,
    extract_environment_definition,
)
from rlenv_decorator_based.registry import get_registry
from rlenv_decorator_based.types import (
    Task,
    Action,
    ActionType,
    Observation,
    StepResult,
    Trajectory,
    DockerRuntimeConfig,
    RuntimeContext,
)


def test_basic_environment_definition():
    """Test basic environment definition with decorators."""

    @env(name="test_env", max_turns=3, description="Test environment")
    class TestEnv:
        @runtime
        def get_runtime(self, task: Task):
            return DockerRuntimeConfig(image="python", tag="3.11")

        @dataset
        def load_tasks(self):
            yield Task(id="1", prompt="test")

        @reset
        def initialize(self, task: Task, runtime_ctx: RuntimeContext):
            return Observation(content="test")

        @step
        def execute(self, action: Action, runtime_ctx: RuntimeContext):
            return StepResult(observation=Observation(content="done"), done=True)

        @score
        def evaluate(self, trajectory: Trajectory):
            return 1.0

    # Check that environment is registered
    registry = get_registry()
    assert "test_env" in registry.list()

    # Check that definition is complete
    env_def = registry.get("test_env")
    assert env_def is not None
    assert env_def.metadata.name == "test_env"
    assert env_def.metadata.max_turns == 3

    # Validate all required methods are present
    env_def.validate()  # Should not raise

    # Cleanup
    registry.unregister("test_env")


def test_optional_decorators():
    """Test optional decorators like on_ready and on_end."""

    @env(name="test_optional", max_turns=5)
    class TestOptionalEnv:
        @runtime
        def get_runtime(self, task: Task):
            return DockerRuntimeConfig(image="python")

        @dataset
        def load_tasks(self):
            yield Task(id="1", prompt="test")

        @reset
        def initialize(self, task: Task, runtime_ctx: RuntimeContext):
            return Observation(content="test")

        @step
        def execute(self, action: Action, runtime_ctx: RuntimeContext):
            return StepResult(observation=Observation(content="done"))

        @score
        def evaluate(self, trajectory: Trajectory):
            return 1.0

        @on_ready
        def setup(self, runtime_ctx: RuntimeContext):
            pass

        @on_end
        def cleanup(self, trajectory: Trajectory):
            pass

    # Check that environment is registered
    registry = get_registry()
    env_def = registry.get("test_optional")
    assert env_def is not None
    assert env_def.on_ready_method is not None
    assert env_def.on_end_method is not None

    # Cleanup
    registry.unregister("test_optional")


def test_environment_metadata():
    """Test environment metadata."""

    @env(
        name="test_metadata",
        max_turns=10,
        description="Test description",
        version="2.0.0",
        tags=["test", "demo"],
        author="Test Author",
    )
    class TestMetadataEnv:
        @runtime
        def get_runtime(self, task: Task):
            return DockerRuntimeConfig(image="python")

        @dataset
        def load_tasks(self):
            yield Task(id="1", prompt="test")

        @reset
        def initialize(self, task: Task, runtime_ctx: RuntimeContext):
            return Observation(content="test")

        @step
        def execute(self, action: Action, runtime_ctx: RuntimeContext):
            return StepResult(observation=Observation(content="done"))

        @score
        def evaluate(self, trajectory: Trajectory):
            return 1.0

    registry = get_registry()
    env_def = registry.get("test_metadata")
    assert env_def is not None

    metadata = env_def.metadata
    assert metadata.name == "test_metadata"
    assert metadata.max_turns == 10
    assert metadata.description == "Test description"
    assert metadata.version == "2.0.0"
    assert "test" in metadata.tags
    assert "demo" in metadata.tags
    assert metadata.author == "Test Author"

    # Cleanup
    registry.unregister("test_metadata")


if __name__ == "__main__":
    test_basic_environment_definition()
    print("✓ test_basic_environment_definition passed")

    test_optional_decorators()
    print("✓ test_optional_decorators passed")

    test_environment_metadata()
    print("✓ test_environment_metadata passed")

    print("\nAll tests passed!")
