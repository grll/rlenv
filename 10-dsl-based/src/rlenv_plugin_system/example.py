"""Complete examples demonstrating the plugin-based RL environment framework."""

import logging
from typing import Optional

from .env import Env
from .types import Task, Observation, StepResult, Trajectory
from .plugins import (
    # Runtime plugins
    DockerPlugin,
    DynamicDockerPlugin,
    ComposePlugin,
    MockPlugin,
    # Dataset plugins
    JSONLDatasetPlugin,
    InMemoryDatasetPlugin,
    DictDatasetPlugin,
    # Step plugins
    BashStepPlugin,
    HTTPStepPlugin,
    CustomStepPlugin,
    # Scoring plugins
    FinalRewardScoringPlugin,
    AverageRewardScoringPlugin,
    SuccessScoringPlugin,
    # Middleware plugins
    LoggingMiddleware,
    RetryMiddleware,
    TimeoutMiddleware,
    MetricsMiddleware,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# Example 1: Simple Code Execution Environment
# ============================================================================

def example_1_simple_code_execution():
    """
    Simple setup with plugins for code execution.
    Uses Docker, JSONL dataset, bash execution, and basic logging.
    """
    logger.info("=" * 80)
    logger.info("Example 1: Simple Code Execution Environment")
    logger.info("=" * 80)

    # Create sample tasks
    tasks = [
        Task(id="task1", prompt="print('Hello, World!')", metadata={"lang": "python"}),
        Task(id="task2", prompt="echo 'Hello from bash'", metadata={"lang": "bash"}),
        Task(id="task3", prompt="ls -la", metadata={"lang": "bash"}),
    ]

    # Create environment with plugins
    env = (
        Env("code_execution", max_turns=5)
        .use(DockerPlugin("python:3.11"))
        .use(InMemoryDatasetPlugin(tasks))
        .use(BashStepPlugin())
        .use(FinalRewardScoringPlugin())
        .use(LoggingMiddleware())
    )

    # Simple agent that just executes the prompt once
    def simple_agent(obs: Observation) -> str:
        if obs.turn == 0:
            # First turn - use the task prompt
            return f"python -c \"{obs.text}\""
        return "exit"  # Done after first execution

    # Collect trajectories
    for trajectory in env.collect_trajectories(num_episodes=3, agent_fn=simple_agent):
        logger.info(f"Completed: {trajectory}")
        logger.info(f"  Steps: {len(trajectory.steps)}")
        logger.info(f"  Total reward: {trajectory.total_reward}")


# ============================================================================
# Example 2: Dynamic Docker Image Selection
# ============================================================================

def example_2_dynamic_docker():
    """
    Dynamic Docker image selection based on task metadata.
    Different tasks use different Docker images.
    """
    logger.info("=" * 80)
    logger.info("Example 2: Dynamic Docker Image Selection")
    logger.info("=" * 80)

    # Create tasks with different language requirements
    tasks = [
        Task(id="py1", prompt="print('Python')", metadata={"lang": "python", "version": "3.11"}),
        Task(id="py2", prompt="print('Python 3.9')", metadata={"lang": "python", "version": "3.9"}),
        Task(id="node1", prompt="console.log('Node.js')", metadata={"lang": "node", "version": "18"}),
    ]

    # Dynamic image selection function
    def get_image(task: Task) -> str:
        lang = task.metadata.get("lang", "python")
        version = task.metadata.get("version", "latest")

        if lang == "python":
            return f"python:{version}"
        elif lang == "node":
            return f"node:{version}"
        else:
            return "ubuntu:latest"

    # Create environment with dynamic Docker plugin
    env = (
        Env("dynamic_code", max_turns=3)
        .use(DynamicDockerPlugin(get_image))
        .use(InMemoryDatasetPlugin(tasks))
        .use(BashStepPlugin())
        .use(FinalRewardScoringPlugin())
        .use(LoggingMiddleware())
    )

    def agent(obs: Observation) -> str:
        if obs.turn == 0:
            # Execute appropriate command based on language
            prompt = obs.text
            if "Node.js" in prompt:
                return f"node -e \"{prompt}\""
            else:
                return f"python -c \"{prompt}\""
        return "exit"

    for trajectory in env.collect_trajectories(agent_fn=agent):
        logger.info(f"Task {trajectory.task.id} completed with reward: {trajectory.total_reward}")


# ============================================================================
# Example 3: Custom Step Plugin
# ============================================================================

def example_3_custom_step_plugin():
    """
    Custom step plugin with specialized logic for handling different action types.
    """
    logger.info("=" * 80)
    logger.info("Example 3: Custom Step Plugin")
    logger.info("=" * 80)

    # Create custom step plugin
    class CodeExecutionStepPlugin(CustomStepPlugin):
        """Custom plugin that handles different code execution types."""

        def __init__(self):
            def custom_step(action: str, runtime) -> StepResult:
                """Handle different action types."""
                if action.startswith("PYTHON:"):
                    code = action[7:]
                    stdout, stderr, rc = runtime.execute(f'python -c "{code}"')
                    reward = 1.0 if rc == 0 else 0.0
                    done = True

                elif action.startswith("BASH:"):
                    cmd = action[5:]
                    stdout, stderr, rc = runtime.execute(cmd)
                    reward = 1.0 if rc == 0 else 0.0
                    done = True

                elif action.startswith("CHECK:"):
                    # Check if a file exists
                    file_path = action[6:]
                    stdout, stderr, rc = runtime.execute(f"test -f {file_path} && echo 'exists' || echo 'missing'")
                    reward = 1.0 if "exists" in stdout else 0.0
                    done = False

                else:
                    stdout = f"Unknown action type: {action}"
                    stderr = ""
                    rc = 1
                    reward = 0.0
                    done = True

                return StepResult(
                    observation=Observation(
                        text=stdout if stdout else stderr,
                        metadata={"return_code": rc}
                    ),
                    reward=reward,
                    done=done,
                    info={"action_type": action.split(":")[0]}
                )

            super().__init__(custom_step)

    # Create tasks
    tasks = [
        Task(id="t1", prompt="Create and check a file"),
    ]

    # Create environment
    env = (
        Env("custom_step", max_turns=10)
        .use(MockPlugin())
        .use(InMemoryDatasetPlugin(tasks))
        .use(CodeExecutionStepPlugin())
        .use(FinalRewardScoringPlugin())
    )

    def agent(obs: Observation) -> str:
        """Multi-step agent using custom action types."""
        if obs.turn == 0:
            return "PYTHON:open('/tmp/test.txt', 'w').write('hello')"
        elif obs.turn == 1:
            return "CHECK:/tmp/test.txt"
        elif obs.turn == 2:
            return "BASH:cat /tmp/test.txt"
        else:
            return "exit"

    for trajectory in env.collect_trajectories(agent_fn=agent):
        logger.info(f"Custom step execution completed: {trajectory}")


# ============================================================================
# Example 4: Middleware Chain
# ============================================================================

def example_4_middleware_chain():
    """
    Comprehensive middleware chain with logging, metrics, timeout, and retry.
    """
    logger.info("=" * 80)
    logger.info("Example 4: Middleware Chain")
    logger.info("=" * 80)

    # Create metrics dictionary
    metrics = {}

    # Create tasks
    tasks = [
        Task(id="t1", prompt="echo 'test 1'"),
        Task(id="t2", prompt="echo 'test 2'"),
    ]

    # Create environment with multiple middleware
    env = (
        Env("monitored", max_turns=5)
        .use(MockPlugin())
        .use(InMemoryDatasetPlugin(tasks))
        .use(BashStepPlugin())
        .use(FinalRewardScoringPlugin())
        # Middleware chain (order matters!)
        .use(LoggingMiddleware(level=logging.DEBUG))
        .use(MetricsMiddleware(metrics_dict=metrics))
        .use(TimeoutMiddleware(seconds=30))
        .use(RetryMiddleware(max_retries=2))
    )

    def agent(obs: Observation) -> str:
        if obs.turn == 0:
            return obs.text
        return "exit"

    # Collect trajectories
    for trajectory in env.collect_trajectories(agent_fn=agent):
        logger.info(f"Trajectory: {trajectory}")

    # Print metrics summary
    if metrics:
        logger.info("Metrics Summary:")
        for metric_name in metrics.get("episodes", 0):
            if isinstance(metrics.get(metric_name), (int, float)):
                logger.info(f"  {metric_name}: {metrics[metric_name]}")


# ============================================================================
# Example 5: HTTP-based Step Execution
# ============================================================================

def example_5_http_step():
    """
    HTTP-based step execution (requires running HTTP service).
    """
    logger.info("=" * 80)
    logger.info("Example 5: HTTP-based Step Execution")
    logger.info("=" * 80)

    tasks = [
        Task(id="api1", prompt="GET /status"),
        Task(id="api2", prompt="POST /execute"),
    ]

    # Create environment with HTTP step plugin
    env = (
        Env("http_env", max_turns=3)
        .use(DockerPlugin(
            "python:3.11",
            ports={"8080": 8080},
            command=["python", "-m", "http.server", "8080"]
        ))
        .use(InMemoryDatasetPlugin(tasks))
        .use(HTTPStepPlugin(endpoint="/execute", base_url="http://localhost:8080"))
        .use(FinalRewardScoringPlugin())
        .use(LoggingMiddleware())
    )

    logger.info("Note: This example requires a running HTTP service")
    logger.info("The environment is configured but not executed")


# ============================================================================
# Example 6: Advanced Agent with Multi-turn Interaction
# ============================================================================

def example_6_multi_turn_agent():
    """
    Multi-turn agent that iteratively solves a task.
    """
    logger.info("=" * 80)
    logger.info("Example 6: Multi-turn Agent")
    logger.info("=" * 80)

    tasks = [
        Task(
            id="debug1",
            prompt="Fix the Python code that has a syntax error",
            metadata={"code": "print('hello world'"}  # Missing closing paren
        ),
    ]

    class DebugAgent:
        """Agent that attempts to debug code over multiple turns."""

        def __init__(self):
            self.attempts = []

        def __call__(self, obs: Observation) -> str:
            if obs.turn == 0:
                # First attempt - try the original code
                code = obs.metadata.get("code", obs.text)
                self.attempts.append(code)
                return f"PYTHON:{code}"

            elif obs.turn < 3 and obs.error:
                # Fix common errors
                last_code = self.attempts[-1]
                if "SyntaxError" in obs.text or "invalid syntax" in obs.text:
                    # Try adding missing parenthesis
                    fixed_code = last_code + ")"
                    self.attempts.append(fixed_code)
                    return f"PYTHON:{fixed_code}"

            # Give up or success
            return "exit"

    env = (
        Env("debug_env", max_turns=5)
        .use(MockPlugin())
        .use(InMemoryDatasetPlugin(tasks))
        .use(BashStepPlugin())
        .use(FinalRewardScoringPlugin())
        .use(LoggingMiddleware())
    )

    agent = DebugAgent()
    for trajectory in env.collect_trajectories(agent_fn=agent):
        logger.info(f"Debug session: {trajectory}")
        logger.info(f"  Attempts made: {len(agent.attempts)}")


# ============================================================================
# Example 7: Batch Trajectory Collection
# ============================================================================

def example_7_batch_collection():
    """
    Collect multiple trajectories in batch for training.
    """
    logger.info("=" * 80)
    logger.info("Example 7: Batch Trajectory Collection")
    logger.info("=" * 80)

    # Generate many tasks
    tasks = [
        Task(id=f"task_{i}", prompt=f"echo 'Task {i}'")
        for i in range(10)
    ]

    env = (
        Env("batch_env", max_turns=3)
        .use(MockPlugin())
        .use(InMemoryDatasetPlugin(tasks))
        .use(BashStepPlugin())
        .use(AverageRewardScoringPlugin())
        .use(LoggingMiddleware(level=logging.WARNING))  # Less verbose
    )

    def random_agent(obs: Observation) -> str:
        """Simple agent that executes the prompt."""
        if obs.turn == 0:
            return obs.text
        return "exit"

    # Collect trajectories
    trajectories = list(env.collect_trajectories(
        num_episodes=10,
        agent_fn=random_agent
    ))

    logger.info(f"Collected {len(trajectories)} trajectories")
    logger.info(f"Average reward: {sum(t.total_reward for t in trajectories) / len(trajectories):.2f}")
    logger.info(f"Success rate: {sum(t.success for t in trajectories) / len(trajectories) * 100:.1f}%")


# ============================================================================
# Main
# ============================================================================

def main():
    """Run all examples."""
    examples = [
        ("Simple Code Execution", example_1_simple_code_execution),
        ("Dynamic Docker", example_2_dynamic_docker),
        ("Custom Step Plugin", example_3_custom_step_plugin),
        ("Middleware Chain", example_4_middleware_chain),
        ("HTTP Step (Config Only)", example_5_http_step),
        ("Multi-turn Agent", example_6_multi_turn_agent),
        ("Batch Collection", example_7_batch_collection),
    ]

    for name, example_fn in examples:
        try:
            logger.info("\n\n")
            example_fn()
            logger.info(f"✓ {name} completed successfully")
        except Exception as e:
            logger.error(f"✗ {name} failed: {e}", exc_info=True)

        logger.info("\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    main()
