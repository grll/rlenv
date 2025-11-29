"""Complete examples of mixin composition for RL environments."""

from .base import BaseEnv
from .types import Task, Observation
from .mixins import (
    # Runtime
    DockerRuntimeMixin,
    DynamicDockerRuntimeMixin,
    ComposeRuntimeMixin,
    DynamicComposeRuntimeMixin,
    HybridRuntimeMixin,
    # Dataset
    JSONLDatasetMixin,
    HuggingFaceDatasetMixin,
    GeneratedDatasetMixin,
    # Step
    HTTPStepMixin,
    CodeExecutionMixin,
    MultiTurnConversationMixin,
    # Scoring
    BinaryRewardMixin,
    TestBasedRewardMixin,
    ShapedRewardMixin,
)


# Example 1: Simple Python Code Execution Environment
class PythonCodeEnv(
    DockerRuntimeMixin,
    JSONLDatasetMixin,
    CodeExecutionMixin,
    TestBasedRewardMixin,
    BaseEnv,
):
    """
    Environment for Python code execution tasks.

    Mixins:
    - DockerRuntimeMixin: Run code in Python container
    - JSONLDatasetMixin: Load tasks from JSONL file
    - CodeExecutionMixin: Execute Python code
    - TestBasedRewardMixin: Reward based on test results
    """

    name = "python_code"
    max_turns = 5

    # Docker config
    docker_image = "python:3.11-slim"
    docker_memory = "2g"
    docker_cpu = 1.0

    # Dataset config
    dataset_path = "python_tasks.jsonl"

    # Execution config
    execution_endpoint = "/execute"
    supported_languages = ["python"]
    code_timeout = 30

    # Reward config
    test_pass_reward = 0.2
    all_tests_bonus = 0.5

    def reset(self, task, runtime):
        """Reset with task prompt."""
        return Observation(
            content=f"Task: {task.prompt}\n\nWrite Python code to solve this task.",
            metadata={"language": "python"}
        )


# Example 2: Multi-Language Code Environment
class MultiLangCodeEnv(
    DynamicDockerRuntimeMixin,
    JSONLDatasetMixin,
    CodeExecutionMixin,
    BinaryRewardMixin,
    BaseEnv,
):
    """
    Environment supporting multiple programming languages.

    The runtime image is selected dynamically based on task metadata.

    Mixins:
    - DynamicDockerRuntimeMixin: Select runtime based on language
    - JSONLDatasetMixin: Load tasks
    - CodeExecutionMixin: Execute code
    - BinaryRewardMixin: Simple success/failure reward
    """

    name = "multi_lang"
    max_turns = 10

    # Dynamic runtime config
    image_mapping = {
        "python": "python:3.11-slim",
        "javascript": "node:20-alpine",
        "rust": "rust:1.75-slim",
        "go": "golang:1.21-alpine",
    }
    default_image = "python:3.11-slim"
    runtime_key_field = "language"

    # Dataset config
    dataset_path = "multilang_tasks.jsonl"

    # Execution config
    supported_languages = ["python", "javascript", "rust", "go"]

    def reset(self, task, runtime):
        """Reset with language-specific prompt."""
        language = task.metadata.get("language", "python")
        return Observation(
            content=f"Task: {task.prompt}\n\nLanguage: {language}",
            metadata={"language": language}
        )


# Example 3: Web Testing Environment with Compose
class WebTestingEnv(
    DynamicComposeRuntimeMixin,
    HuggingFaceDatasetMixin,
    HTTPStepMixin,
    MultiTurnConversationMixin,
    ShapedRewardMixin,
    BaseEnv,
):
    """
    Environment for web application testing.

    Uses Docker Compose to run full web stacks (app + database + cache).

    Mixins:
    - DynamicComposeRuntimeMixin: Select compose file based on task
    - HuggingFaceDatasetMixin: Load tasks from HF dataset
    - HTTPStepMixin: Interact via HTTP API
    - MultiTurnConversationMixin: Track conversation history
    - ShapedRewardMixin: Shaped rewards for progress
    """

    name = "web_testing"
    max_turns = 15

    # Compose config
    compose_mapping = {
        "simple": "compose/simple.yml",
        "with_db": "compose/with_db.yml",
        "full_stack": "compose/full_stack.yml",
    }
    compose_key_field = "stack_type"
    main_service = "app"

    # Dataset config
    hf_dataset = "my_org/web_test_tasks"
    hf_split = "train"
    prompt_field = "test_description"

    # HTTP config
    step_endpoint = "/api/test"
    reset_endpoint = "/api/reset"

    # Reward config
    completion_reward = 1.0
    progress_reward_weight = 0.1
    error_penalty = -0.1


# Example 4: Generated Math Environment
class MathEnv(
    DockerRuntimeMixin,
    GeneratedDatasetMixin,
    CodeExecutionMixin,
    ShapedRewardMixin,
    BaseEnv,
):
    """
    Environment with synthetically generated math problems.

    Mixins:
    - DockerRuntimeMixin: Run in Python container
    - GeneratedDatasetMixin: Generate synthetic tasks
    - CodeExecutionMixin: Execute Python solutions
    - ShapedRewardMixin: Shaped rewards
    """

    name = "math"
    max_turns = 5

    # Docker config
    docker_image = "python:3.11-slim"

    # Dataset config
    num_tasks = 1000
    task_seed = 42

    def generate_task(self, index: int) -> Task:
        """Generate a synthetic math problem."""
        import random
        random.seed(self.task_seed + index)

        a = random.randint(1, 100)
        b = random.randint(1, 100)
        operation = random.choice(["+", "-", "*"])

        if operation == "+":
            answer = a + b
            prompt = f"Calculate {a} + {b}"
        elif operation == "-":
            answer = a - b
            prompt = f"Calculate {a} - {b}"
        else:
            answer = a * b
            prompt = f"Calculate {a} * {b}"

        return Task(
            id=f"math_{index}",
            prompt=prompt,
            metadata={"operation": operation, "a": a, "b": b},
            expected_output=str(answer),
        )

    def reset(self, task, runtime):
        """Reset with math problem."""
        return Observation(
            content=f"{task.prompt}\n\nWrite Python code that prints the answer.",
        )


# Example 5: Hybrid Runtime Environment
class AdaptiveCodeEnv(
    HybridRuntimeMixin,
    JSONLDatasetMixin,
    CodeExecutionMixin,
    TestBasedRewardMixin,
    BaseEnv,
):
    """
    Environment that adapts runtime based on task complexity.

    Simple tasks use Docker, complex tasks use Compose with additional services.

    Mixins:
    - HybridRuntimeMixin: Choose runtime based on complexity
    - JSONLDatasetMixin: Load tasks
    - CodeExecutionMixin: Execute code
    - TestBasedRewardMixin: Test-based rewards
    """

    name = "adaptive_code"
    max_turns = 10

    # Hybrid runtime config
    docker_image = "python:3.11-slim"
    compose_file = "compose/full_dev.yml"
    complexity_threshold = 7  # Use compose if complexity >= 7

    # Dataset config
    dataset_path = "adaptive_tasks.jsonl"
    metadata_fields = ["complexity", "needs_services"]


# Example 6: Conversational Code Review
class CodeReviewEnv(
    DockerRuntimeMixin,
    JSONLDatasetMixin,
    MultiTurnConversationMixin,
    HTTPStepMixin,
    ShapedRewardMixin,
    BaseEnv,
):
    """
    Environment for code review conversations.

    Agent engages in multi-turn dialogue about code quality.

    Mixins:
    - DockerRuntimeMixin: Run review service
    - JSONLDatasetMixin: Load code samples
    - MultiTurnConversationMixin: Track conversation
    - HTTPStepMixin: Communicate with review service
    - ShapedRewardMixin: Reward improvements
    """

    name = "code_review"
    max_turns = 20

    # Docker config
    docker_image = "code-review-service:latest"
    docker_ports = {8080: 8080}

    # Dataset config
    dataset_path = "code_samples.jsonl"

    # HTTP config
    step_endpoint = "/review"
    reset_endpoint = "/start_review"


# Example 7: Custom Behavior with Method Override
class CustomPythonEnv(
    DockerRuntimeMixin,
    JSONLDatasetMixin,
    CodeExecutionMixin,
    BaseEnv,
):
    """
    Example showing how to override mixin behavior.
    """

    name = "custom_python"
    docker_image = "python:3.11-slim"
    dataset_path = "custom_tasks.jsonl"

    def compute_reward(self, task, action, result):
        """Custom reward logic."""
        # Base reward from execution success
        base_reward = 0.5 if result.get("success") else 0.0

        # Bonus for code quality
        code_length = len(action)
        efficiency_bonus = max(0, 1.0 - code_length / 1000)

        # Penalty for errors
        error_penalty = -0.2 if result.get("error") else 0.0

        return base_reward + efficiency_bonus + error_penalty

    def check_done(self, task, result):
        """Custom termination logic."""
        # Done if successful or out of turns
        if result.get("success"):
            return True

        self._turn_count = getattr(self, '_turn_count', 0) + 1
        return self._turn_count >= self.max_turns


# Helper function to create and run an environment
def demo_environment(env_class, num_episodes: int = 5):
    """
    Demonstrate an environment.

    Args:
        env_class: Environment class to instantiate
        num_episodes: Number of episodes to run
    """
    from .runtime import RuntimeManager

    print(f"\n{'='*60}")
    print(f"Demo: {env_class.name}")
    print(f"{'='*60}\n")

    env = env_class()

    # Print mixin composition
    mixins = [cls.__name__ for cls in env_class.__mro__ if cls.__name__.endswith("Mixin")]
    print(f"Mixins: {', '.join(mixins)}\n")

    with RuntimeManager() as runtime_manager:
        for i, task in enumerate(env.get_dataset()):
            if i >= num_episodes:
                break

            print(f"\nEpisode {i+1}: {task.id}")
            print(f"Prompt: {task.prompt[:100]}...")

            # Get runtime and start it
            runtime_config = env.get_runtime(task)
            print(f"Runtime: {runtime_config.runtime_type.value}")

            # Note: Actual runtime start would happen here
            # For demo, we just show the configuration
            print(f"Config: {runtime_config.to_dict()}")

    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    # Demo each environment
    print("RL Environment Mixin Composition Examples")
    print("=" * 60)

    # Show environment classes
    environments = [
        PythonCodeEnv,
        MultiLangCodeEnv,
        WebTestingEnv,
        MathEnv,
        AdaptiveCodeEnv,
        CodeReviewEnv,
        CustomPythonEnv,
    ]

    for env_class in environments:
        env = env_class()
        mixins = [cls.__name__ for cls in env_class.__mro__ if cls.__name__.endswith("Mixin")]

        print(f"\n{env.name}:")
        print(f"  Mixins: {', '.join(mixins)}")
        print(f"  Max turns: {env.max_turns}")

    print("\n" + "="*60)
    print("\nTo run a demo:")
    print("  from rlenv_mixin_composition.example import demo_environment, PythonCodeEnv")
    print("  demo_environment(PythonCodeEnv)")
