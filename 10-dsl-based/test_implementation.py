#!/usr/bin/env python3
"""Test script to verify the DSL-based RL environment implementation."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from rlenv_dsl_based import (
    parse_dsl,
    create_env,
    DSLParser,
    DSLInterpreter,
    Task,
)


def test_inline_dsl():
    """Test inline DSL parsing and environment creation."""
    print("\n=== Test 1: Inline DSL Parsing ===")

    dsl = """
env test_env:
    max_turns: 3

    runtime:
        type: docker
        image: "python:3.11"

    dataset:
        from: jsonl("src/rlenv_dsl_based/examples/tasks.jsonl")

    reset:
        prompt: |
            Task: {{ task.prompt }}

    step:
        default:
            observation: "Action received: " + action
            reward: 0.1
            done: false

    score:
        trajectory.total_reward
"""

    try:
        # Parse DSL
        parser = DSLParser()
        ast = parser.parse(dsl)

        print(f"✓ Parsed DSL successfully")
        print(f"  Environment name: {ast.name}")
        print(f"  Max turns: {ast.max_turns}")
        print(f"  Runtime type: {ast.runtime.type}")

        # Create environment
        interpreter = DSLInterpreter()
        env = interpreter.interpret(ast)

        print(f"✓ Created environment successfully")
        print(f"  Name: {env.name}")
        print(f"  Max turns: {env.max_turns}")

        # Load tasks
        env.load_tasks()
        print(f"✓ Loaded {len(env.tasks)} tasks")

        return True
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_file_dsl():
    """Test loading DSL from file."""
    print("\n=== Test 2: File-based DSL ===")

    dsl_file = "src/rlenv_dsl_based/examples/code_env.dsl"

    try:
        env = create_env(dsl_file)
        print(f"✓ Loaded environment from file")
        print(f"  Name: {env.name}")
        print(f"  Max turns: {env.max_turns}")

        # Load tasks
        env.load_tasks()
        print(f"✓ Loaded {len(env.tasks)} tasks")

        if env.tasks:
            task = env.tasks[0]
            print(f"  First task: {task.id}")
            print(f"  Prompt: {task.prompt[:50]}...")

        return True
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_dsl_components():
    """Test individual DSL components."""
    print("\n=== Test 3: DSL Components ===")

    try:
        # Test parser
        parser = DSLParser()
        print("✓ DSL Parser initialized")

        # Test interpreter
        interpreter = DSLInterpreter()
        print("✓ DSL Interpreter initialized")

        # Test builtins
        from rlenv_dsl_based.builtins import DSL_BUILTINS
        print(f"✓ Built-in functions available: {len(DSL_BUILTINS)}")
        print(f"  Functions: {', '.join(list(DSL_BUILTINS.keys())[:5])}...")

        # Test types
        from rlenv_dsl_based.types import Task, Trajectory, Step
        task = Task(id="test", prompt="test prompt")
        print(f"✓ Task created: {task.id}")

        return True
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_conditional_runtime():
    """Test conditional runtime selection."""
    print("\n=== Test 4: Conditional Runtime ===")

    dsl = """
env multi_lang:
    max_turns: 3

    runtime:
        type: docker
        when task.metadata.language == "python":
            image: "python:3.11"
        when task.metadata.language == "node":
            image: "node:20"
        default:
            image: "python:3.11"

    dataset:
        from: jsonl("src/rlenv_dsl_based/examples/tasks.jsonl")

    reset:
        prompt: "{{ task.prompt }}"

    step:
        default:
            observation: "OK"
            done: true
"""

    try:
        env = parse_dsl(dsl)
        print(f"✓ Parsed conditional runtime DSL")
        print(f"  Conditions: {len(env.runtime_config.conditions)}")

        return True
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_pattern_matching():
    """Test pattern matching in step handlers."""
    print("\n=== Test 5: Pattern Matching ===")

    dsl = """
env pattern_test:
    max_turns: 3

    runtime:
        type: docker
        image: "python:3.11"

    dataset:
        from: jsonl("src/rlenv_dsl_based/examples/tasks.jsonl")

    reset:
        prompt: "Test"

    step:
        on contains(action, "quit"):
            observation: "Quitting"
            reward: 0.0
            done: true

        on contains(action, "help"):
            observation: "Help message"
            reward: 0.0
            done: false

        default:
            observation: "Unknown"
            done: false
"""

    try:
        env = parse_dsl(dsl)
        print(f"✓ Parsed pattern matching DSL")
        print(f"  Handlers: {len(env.step_fn.__code__.co_freevars) if hasattr(env.step_fn, '__code__') else 'N/A'}")

        return True
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("DSL-based RL Environment - Implementation Test")
    print("=" * 60)

    results = []

    # Run tests
    results.append(("Inline DSL Parsing", test_inline_dsl()))
    results.append(("File-based DSL", test_file_dsl()))
    results.append(("DSL Components", test_dsl_components()))
    results.append(("Conditional Runtime", test_conditional_runtime()))
    results.append(("Pattern Matching", test_pattern_matching()))

    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")

    print(f"\nTotal: {passed}/{total} tests passed")
    print("=" * 60 + "\n")

    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
