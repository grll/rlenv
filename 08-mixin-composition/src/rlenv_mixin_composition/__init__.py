"""
RL Environment Framework with Mixin Composition.

This framework allows you to compose RL environments by mixing together
reusable behavior modules (mixins):

- Runtime mixins: Docker, Compose, dynamic selection
- Dataset mixins: JSONL, HuggingFace, generated, CSV
- Step mixins: HTTP, code execution, conversation tracking
- Scoring mixins: Binary, sparse, shaped, test-based, etc.

Example:
    >>> from rlenv_mixin_composition import (
    ...     BaseEnv,
    ...     DockerRuntimeMixin,
    ...     JSONLDatasetMixin,
    ...     CodeExecutionMixin,
    ...     TestBasedRewardMixin,
    ... )
    ...
    >>> class MyEnv(
    ...     BaseEnv,
    ...     DockerRuntimeMixin,
    ...     JSONLDatasetMixin,
    ...     CodeExecutionMixin,
    ...     TestBasedRewardMixin,
    ... ):
    ...     name = "my_env"
    ...     docker_image = "python:3.11"
    ...     dataset_path = "tasks.jsonl"
    ...
    >>> env = MyEnv()
    >>> # Use with RuntimeManager and server
"""

from .types import (
    Task,
    Observation,
    StepResult,
    RuntimeConfig,
    RuntimeContext,
    Episode,
    TrajectoryBatch,
    DockerRuntimeConfig,
    DockerComposeRuntimeConfig,
    RuntimeType,
)

from .base import BaseEnv

from .runtime import RuntimeManager

from .server import create_app, run_server

from .mixins import (
    # Runtime mixins
    DockerRuntimeMixin,
    DynamicDockerRuntimeMixin,
    ComposeRuntimeMixin,
    DynamicComposeRuntimeMixin,
    ResourceScalingMixin,
    HybridRuntimeMixin,
    # Dataset mixins
    JSONLDatasetMixin,
    HuggingFaceDatasetMixin,
    GeneratedDatasetMixin,
    CombinedDatasetMixin,
    FilteredDatasetMixin,
    CSVDatasetMixin,
    DirectoryDatasetMixin,
    # Step mixins
    HTTPStepMixin,
    CodeExecutionMixin,
    MultiTurnConversationMixin,
    ToolCallingMixin,
    FileSystemMixin,
    TestRunnerMixin,
    # Scoring mixins
    BinaryRewardMixin,
    SparseRewardMixin,
    ShapedRewardMixin,
    TestBasedRewardMixin,
    MultiObjectiveRewardMixin,
    DenseRewardMixin,
    LevenshteinRewardMixin,
    TimeBasedRewardMixin,
    HumanFeedbackRewardMixin,
    CustomRewardMixin,
    CompositeRewardMixin,
)

__version__ = "0.1.0"

__all__ = [
    # Core types
    "Task",
    "Observation",
    "StepResult",
    "RuntimeConfig",
    "RuntimeContext",
    "Episode",
    "TrajectoryBatch",
    "DockerRuntimeConfig",
    "DockerComposeRuntimeConfig",
    "RuntimeType",
    # Base class
    "BaseEnv",
    # Runtime
    "RuntimeManager",
    # Server
    "create_app",
    "run_server",
    # Runtime mixins
    "DockerRuntimeMixin",
    "DynamicDockerRuntimeMixin",
    "ComposeRuntimeMixin",
    "DynamicComposeRuntimeMixin",
    "ResourceScalingMixin",
    "HybridRuntimeMixin",
    # Dataset mixins
    "JSONLDatasetMixin",
    "HuggingFaceDatasetMixin",
    "GeneratedDatasetMixin",
    "CombinedDatasetMixin",
    "FilteredDatasetMixin",
    "CSVDatasetMixin",
    "DirectoryDatasetMixin",
    # Step mixins
    "HTTPStepMixin",
    "CodeExecutionMixin",
    "MultiTurnConversationMixin",
    "ToolCallingMixin",
    "FileSystemMixin",
    "TestRunnerMixin",
    # Scoring mixins
    "BinaryRewardMixin",
    "SparseRewardMixin",
    "ShapedRewardMixin",
    "TestBasedRewardMixin",
    "MultiObjectiveRewardMixin",
    "DenseRewardMixin",
    "LevenshteinRewardMixin",
    "TimeBasedRewardMixin",
    "HumanFeedbackRewardMixin",
    "CustomRewardMixin",
    "CompositeRewardMixin",
]
