"""Simple demo of the decorator-based framework without Docker."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from rlenv_decorator_based.decorators import (
    env,
    runtime,
    dataset,
    reset,
    step,
    score,
    on_ready,
    on_end,
)
from rlenv_decorator_based.types import (
    Action,
    ActionType,
    DockerRuntimeConfig,
    Observation,
    RuntimeContext,
    StepResult,
    Task,
    Trajectory,
)
from rlenv_decorator_based.registry import get_environment


# Define a simple mock runtime context for demo purposes
class MockRuntimeContext(RuntimeContext):
    """Mock runtime for demo without Docker."""

    def __init__(self):
        super().__init__(
            runtime_type="local",
            metadata={"mock": True},
        )
        self.files = {}
        self.command_history = []

    def exec_command(self, command: str, workdir=None):
        """Mock command execution."""
        self.command_history.append(command)

        # Simulate some basic commands
        if command.startswith("echo"):
            output = command.replace("echo ", "").strip('"').strip("'")
            return {"output": output, "error": "", "exit_code": 0, "success": True}
        elif "python" in command and "add" in command:
            return {"output": "5", "error": "", "exit_code": 0, "success": True}
        else:
            return {
                "output": f"Executed: {command}",
                "error": "",
                "exit_code": 0,
                "success": True,
            }

    def read_file(self, path: str) -> str:
        """Mock file reading."""
        return self.files.get(path, "")

    def write_file(self, path: str, content: str) -> None:
        """Mock file writing."""
        self.files[path] = content


@env(
    name="demo_math",
    max_turns=3,
    description="Demo math problem environment",
    tags=["demo", "math"],
)
class DemoMathEnv:
    """Simple math environment for demonstration."""

    def __init__(self):
        self.attempts = 0

    @runtime
    def get_runtime(self, task: Task):
        """Return runtime config (we'll use mock for demo)."""
        return DockerRuntimeConfig(image="python", tag="3.11")

    @dataset
    def load_tasks(self):
        """Generate demo tasks."""
        tasks = [
            {"id": "math_1", "prompt": "What is 2 + 3?", "answer": "5"},
            {"id": "math_2", "prompt": "What is 10 - 4?", "answer": "6"},
            {"id": "math_3", "prompt": "What is 3 * 4?", "answer": "12"},
        ]

        for task_data in tasks:
            yield Task(
                id=task_data["id"],
                prompt=task_data["prompt"],
                metadata={"answer": task_data["answer"]},
            )

    @on_ready
    def setup(self, runtime_ctx: RuntimeContext):
        """Setup hook - called when runtime is ready."""
        print("🚀 Runtime is ready!")

    @reset
    def initialize(self, task: Task, runtime_ctx: RuntimeContext):
        """Initialize episode."""
        self.attempts = 0
        print(f"\n📝 New task: {task.prompt}")
        return Observation(
            content=f"Solve this problem: {task.prompt}\nYou have 3 attempts.",
            metadata={"task_id": task.id},
        )

    @step
    def execute(self, action: Action, runtime_ctx: RuntimeContext):
        """Execute an action."""
        self.attempts += 1

        # Get the correct answer from the current task
        # (In a real scenario, we'd track the current task)
        answer = action.content.strip()

        # For demo, we'll check if it's a number
        try:
            int(answer)
            is_valid = True
        except ValueError:
            is_valid = False

        if not is_valid:
            return StepResult(
                observation=Observation(
                    content=f"Invalid answer '{answer}'. Please provide a number."
                ),
                reward=-0.1,
                done=False,
                info={"attempt": self.attempts},
            )

        # Check if answer is correct (simplified for demo)
        is_correct = answer in ["5", "6", "12"]  # Any of our demo answers

        if is_correct:
            return StepResult(
                observation=Observation(content=f"✓ Correct! The answer is {answer}."),
                reward=1.0,
                done=True,
                info={"success": True, "attempts": self.attempts},
            )
        else:
            if self.attempts >= 3:
                return StepResult(
                    observation=Observation(
                        content=f"✗ Incorrect. No more attempts left."
                    ),
                    reward=0.0,
                    done=True,
                    info={"success": False, "attempts": self.attempts},
                )
            else:
                return StepResult(
                    observation=Observation(
                        content=f"✗ Incorrect. You have {3 - self.attempts} attempts left."
                    ),
                    reward=-0.2,
                    done=False,
                    info={"attempt": self.attempts},
                )

    @score
    def evaluate(self, trajectory: Trajectory):
        """Score the trajectory."""
        if trajectory.success:
            # Bonus for fewer attempts
            attempts = trajectory.steps[-1][1].info.get("attempts", 3)
            return 1.0 - (attempts - 1) * 0.2
        return 0.0

    @on_end
    def cleanup(self, trajectory: Trajectory):
        """Cleanup hook - called when episode ends."""
        print(f"🏁 Episode ended!")
        print(f"   Success: {trajectory.success}")
        print(f"   Total reward: {trajectory.total_reward:.2f}")


def run_demo():
    """Run a demo episode."""
    print("=" * 60)
    print("Decorator-Based RL Environment Framework Demo")
    print("=" * 60)

    # Get environment
    env_def = get_environment("demo_math")
    if not env_def:
        print("❌ Environment not found!")
        return

    print(f"\n✓ Found environment: {env_def.metadata.name}")
    print(f"  Description: {env_def.metadata.description}")
    print(f"  Max turns: {env_def.metadata.max_turns}")

    # Create environment instance
    env = env_def.create_instance()

    # Create a task
    task = Task(
        id="demo_task",
        prompt="What is 2 + 3?",
        metadata={"answer": "5"},
    )

    # Create mock runtime context
    runtime_ctx = MockRuntimeContext()

    # Call on_ready if defined
    if env_def.on_ready_method:
        env_def.on_ready_method(env, runtime_ctx)

    # Reset environment
    observation = env_def.reset_method(env, task, runtime_ctx)
    print(f"Initial observation: {observation.content}")

    # Create trajectory
    trajectory = Trajectory(task=task)

    # Simulate agent taking actions
    actions = [
        ("3", "Let's try 3"),
        ("4", "Maybe 4?"),
        ("5", "It must be 5!"),
    ]

    for i, (answer, reasoning) in enumerate(actions):
        print(f"\n--- Turn {i + 1} ---")
        print(f"Agent reasoning: {reasoning}")
        print(f"Agent action: Submit answer '{answer}'")

        action = Action(type=ActionType.SUBMIT, content=answer)
        result = env_def.step_method(env, action, runtime_ctx)

        trajectory.add_step(action, result)

        print(f"Environment: {result.observation.content}")
        print(f"Reward: {result.reward:+.1f}")

        if result.done:
            print(f"Episode finished!")
            break

    # Call on_end if defined
    if env_def.on_end_method:
        env_def.on_end_method(env, trajectory)

    # Score trajectory
    final_score = env_def.score_method(env, trajectory)
    print(f"\n{'=' * 60}")
    print(f"Final Score: {final_score:.2f}")
    print(f"{'=' * 60}")


def demo_multiple_environments():
    """Demo with multiple environments."""
    from rlenv_decorator_based import list_environments

    print("\n" + "=" * 60)
    print("Registered Environments")
    print("=" * 60)

    envs = list_environments()
    for env_name in envs:
        env_def = get_environment(env_name)
        print(f"\n📦 {env_name}")
        print(f"   Description: {env_def.metadata.description}")
        print(f"   Max turns: {env_def.metadata.max_turns}")
        print(f"   Version: {env_def.metadata.version}")
        if env_def.metadata.tags:
            print(f"   Tags: {', '.join(env_def.metadata.tags)}")


if __name__ == "__main__":
    # Run the demo
    run_demo()

    # Show all registered environments
    demo_multiple_environments()
