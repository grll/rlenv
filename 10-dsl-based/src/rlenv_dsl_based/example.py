"""Example usage of DSL-based RL environments."""

from pathlib import Path
from .dsl import DSLParser, DSLInterpreter


def parse_dsl(dsl_text: str):
    """Parse DSL text and create environment.

    Args:
        dsl_text: DSL definition as string

    Returns:
        Env: Configured environment

    Example:
        >>> dsl = '''
        ... env simple:
        ...     max_turns: 3
        ...     runtime:
        ...         type: docker
        ...         image: "python:3.11"
        ...     dataset:
        ...         from: jsonl("tasks.jsonl")
        ...     reset:
        ...         prompt: "{{ task.prompt }}"
        ...     step:
        ...         default:
        ...             observation: "Action received"
        ...             done: false
        ... '''
        >>> env = parse_dsl(dsl)
        >>> env.load_tasks()
    """
    parser = DSLParser()
    ast = parser.parse(dsl_text)

    interpreter = DSLInterpreter()
    env = interpreter.interpret(ast)

    return env


def create_env(dsl_file: str):
    """Create environment from DSL file.

    Args:
        dsl_file: Path to DSL file

    Returns:
        Env: Configured environment

    Example:
        >>> env = create_env("examples/code_env.dsl")
        >>> env.load_tasks()
        >>> reset_result = env.reset()
        >>> print(reset_result.observation)
    """
    dsl_path = Path(dsl_file)
    with open(dsl_path) as f:
        dsl_text = f.read()

    return parse_dsl(dsl_text)


def example_inline_dsl():
    """Example: Create environment from inline DSL."""
    print("\n=== Example: Inline DSL ===\n")

    dsl = """
env simple_math:
    max_turns: 3

    runtime:
        type: docker
        image: "python:3.11"

    dataset:
        from: jsonl("examples/tasks.jsonl")

    reset:
        prompt: |
            Solve this math problem:
            {{ task.prompt }}

            Provide your answer as a number.

    step:
        on contains(action, "="):
            observation: "Answer recorded: " + action
            reward: 1.0
            done: true

        default:
            observation: "Please provide an answer"
            reward: 0.0
            done: false

    score:
        trajectory.total_reward
"""

    env = parse_dsl(dsl)
    print(f"Created environment: {env.name}")
    print(f"Max turns: {env.max_turns}")


def example_file_dsl():
    """Example: Load environment from file."""
    print("\n=== Example: File DSL ===\n")

    dsl_file = "examples/code_env.dsl"

    try:
        env = create_env(dsl_file)
        env.load_tasks()

        print(f"Loaded environment: {env.name}")
        print(f"Number of tasks: {len(env.tasks)}")
        print(f"Max turns: {env.max_turns}")

    except FileNotFoundError:
        print(f"File not found: {dsl_file}")
        print("Make sure to run this from the project root or create the example file first.")


def example_interactive():
    """Example: Run environment interactively."""
    print("\n=== Example: Interactive Mode ===\n")

    dsl = """
env echo:
    max_turns: 3

    runtime:
        type: docker
        image: "python:3.11"

    dataset:
        from: jsonl("examples/tasks.jsonl")

    reset:
        prompt: "Echo environment ready. Type anything and I'll echo it back."

    step:
        default:
            observation: "Echo: " + action
            reward: 0.1
            done: false
"""

    env = parse_dsl(dsl)

    # Note: This would start interactive mode
    # env.run_interactive()

    print(f"Created {env.name} environment")
    print("Call env.run_interactive() to start interactive mode")


def example_agent():
    """Example: Run environment with an agent."""
    print("\n=== Example: Agent Interaction ===\n")

    dsl = """
env number_guessing:
    max_turns: 5

    runtime:
        type: docker
        image: "python:3.11"

    dataset:
        from: jsonl("examples/tasks.jsonl")

    reset:
        prompt: "Guess a number between 1 and 10."

    step:
        on action == "5":
            observation: "Correct!"
            reward: 1.0
            done: true

        default:
            observation: "Wrong guess. Try again."
            reward: -0.1
            done: false
"""

    env = parse_dsl(dsl)

    # Simple agent that always guesses 5
    def simple_agent(observation: str) -> str:
        print(f"Observation: {observation}")
        return "5"

    # Run episode
    print("Running episode with simple agent...")
    # trajectory = env.run_episode(simple_agent)
    # print(f"Total reward: {trajectory.total_reward}")

    print("Agent function defined. Call env.run_episode(agent) to run.")


def example_trajectory_collection():
    """Example: Collect multiple trajectories."""
    print("\n=== Example: Trajectory Collection ===\n")

    dsl = """
env test_env:
    max_turns: 2

    runtime:
        type: docker
        image: "python:3.11"

    dataset:
        from: jsonl("examples/tasks.jsonl")

    reset:
        prompt: "Task: {{ task.prompt }}"

    step:
        default:
            observation: "Processed"
            reward: 0.5
            done: true
"""

    env = parse_dsl(dsl)

    # Define agent
    def random_agent(observation: str) -> str:
        return "random_action"

    # Collect trajectories
    print("Collecting trajectories...")
    # trajectories = env.collect_trajectories(random_agent, num_episodes=3)
    # print(f"Collected {len(trajectories)} trajectories")

    print("Agent defined. Call env.collect_trajectories(agent, num_episodes) to collect.")


def example_conditional_runtime():
    """Example: Conditional runtime selection."""
    print("\n=== Example: Conditional Runtime ===\n")

    dsl = """
env multi_language:
    max_turns: 5

    runtime:
        type: docker
        when task.metadata.language == "python":
            image: "python:3.11"
        when task.metadata.language == "javascript":
            image: "node:20"
        when task.metadata.language == "rust":
            image: "rust:1.75"
        default:
            image: "python:3.11"

    dataset:
        from: jsonl("examples/tasks.jsonl")
        transform: {
            id: item.id,
            prompt: item.prompt,
            metadata: {language: item.language}
        }

    reset:
        prompt: "Solve in {{ task.metadata.language }}: {{ task.prompt }}"

    step:
        default:
            observation: "Code executed"
            done: true
"""

    env = parse_dsl(dsl)
    print(f"Created {env.name} with dynamic runtime selection")
    print("Runtime will be selected based on task.metadata.language")


def main():
    """Run all examples."""
    print("\n" + "=" * 60)
    print("DSL-based RL Environment - Examples")
    print("=" * 60)

    example_inline_dsl()
    example_file_dsl()
    example_interactive()
    example_agent()
    example_trajectory_collection()
    example_conditional_runtime()

    print("\n" + "=" * 60)
    print("Examples completed!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
