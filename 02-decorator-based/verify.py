"""Verification script for the decorator-based RL environment framework."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))


def verify_imports():
    """Verify all imports work."""
    print("Testing imports...")
    try:
        from rlenv_decorator_based import (
            # Types
            Action,
            ActionType,
            DockerComposeRuntimeConfig,
            DockerRuntimeConfig,
            EnvironmentMetadata,
            Observation,
            RuntimeConfig,
            RuntimeContext,
            RuntimeType,
            StepResult,
            Task,
            Trajectory,
            # Decorators
            env,
            runtime,
            dataset,
            reset,
            step,
            score,
            on_ready,
            on_end,
            validator,
            middleware,
            EnvironmentDefinition,
            extract_environment_definition,
            # Registry
            EnvironmentRegistry,
            get_registry,
            get_environment,
            list_environments,
            discover_environments,
            # Runtime
            RuntimeManager,
            # Server
            EnvironmentServer,
            create_app,
            run_server,
        )
        print("  ✅ All imports successful")
        return True
    except Exception as e:
        print(f"  ❌ Import failed: {e}")
        return False


def verify_environment_registration():
    """Verify environment registration works."""
    print("\nTesting environment registration...")
    try:
        from rlenv_decorator_based.decorators import env, runtime, dataset, reset, step, score
        from rlenv_decorator_based.types import Task, Action, Observation, StepResult, Trajectory, DockerRuntimeConfig, RuntimeContext
        from rlenv_decorator_based.registry import get_registry

        # Clear registry
        registry = get_registry()
        initial_count = len(registry.list())

        @env(name="verify_test_env", max_turns=5)
        class VerifyTestEnv:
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

        # Check registration
        assert "verify_test_env" in registry.list()
        assert len(registry.list()) == initial_count + 1

        # Cleanup
        registry.unregister("verify_test_env")

        print("  ✅ Environment registration works")
        return True
    except Exception as e:
        print(f"  ❌ Registration failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_decorator_validation():
    """Verify decorator validation works."""
    print("\nTesting decorator validation...")
    try:
        from rlenv_decorator_based.decorators import env, runtime, dataset, reset, step, score
        from rlenv_decorator_based.types import Task, Action, Observation, StepResult, Trajectory, DockerRuntimeConfig, RuntimeContext
        from rlenv_decorator_based.registry import get_registry

        registry = get_registry()

        # Try to create incomplete environment - should fail on decoration
        validation_failed = False
        try:
            @env(name="incomplete_env", max_turns=5)
            class IncompleteEnv:
                @runtime
                def get_runtime(self, task: Task):
                    return DockerRuntimeConfig(image="python")

                # Missing dataset, reset, step, score

        except ValueError as e:
            # Expected - validation should fail during decoration
            validation_failed = True
            assert "missing required decorators" in str(e).lower()

        if not validation_failed:
            print("  ❌ Validation should have failed during decoration")
            registry.unregister("incomplete_env")
            return False

        print("  ✅ Decorator validation works")
        return True
    except Exception as e:
        print(f"  ❌ Validation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_example_environments():
    """Verify example environments are registered."""
    print("\nTesting example environments...")
    try:
        # Import example to register environments
        import rlenv_decorator_based.example
        from rlenv_decorator_based import list_environments, get_environment

        envs = list_environments()
        print(f"  Found {len(envs)} environments: {envs}")

        # Check specific environments
        assert "code_execution" in envs
        assert "web_service_test" in envs

        # Get environment details
        code_env = get_environment("code_execution")
        assert code_env is not None
        assert code_env.metadata.name == "code_execution"
        assert code_env.metadata.max_turns == 5

        print("  ✅ Example environments registered correctly")
        return True
    except Exception as e:
        print(f"  ❌ Example environment check failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_environment_definition():
    """Verify environment definition extraction."""
    print("\nTesting environment definition extraction...")
    try:
        from rlenv_decorator_based import get_environment

        # Import example
        import rlenv_decorator_based.example

        # Get environment
        env_def = get_environment("code_execution")
        assert env_def is not None

        # Check all methods are extracted
        assert env_def.runtime_method is not None
        assert env_def.dataset_method is not None
        assert env_def.reset_method is not None
        assert env_def.step_method is not None
        assert env_def.score_method is not None
        assert env_def.on_ready_method is not None
        assert env_def.on_end_method is not None

        # Check metadata
        assert env_def.metadata.name == "code_execution"
        assert env_def.metadata.max_turns == 5
        assert "code" in env_def.metadata.tags

        print("  ✅ Environment definition extraction works")
        return True
    except Exception as e:
        print(f"  ❌ Definition extraction failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_server_creation():
    """Verify server can be created."""
    print("\nTesting server creation...")
    try:
        from rlenv_decorator_based import create_app
        import rlenv_decorator_based.example

        # Create app
        app = create_app()
        assert app is not None
        assert app.title == "RL Environment Server"

        print("  ✅ Server creation works")
        return True
    except Exception as e:
        print(f"  ❌ Server creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_file_structure():
    """Verify all required files exist."""
    print("\nTesting file structure...")
    try:
        base_path = Path(__file__).parent
        required_files = [
            "src/rlenv_decorator_based/__init__.py",
            "src/rlenv_decorator_based/types.py",
            "src/rlenv_decorator_based/decorators.py",
            "src/rlenv_decorator_based/registry.py",
            "src/rlenv_decorator_based/runtime.py",
            "src/rlenv_decorator_based/server.py",
            "src/rlenv_decorator_based/example.py",
            "tests/test_decorators.py",
            "main.py",
            "demo.py",
            "pyproject.toml",
            "README.md",
        ]

        missing = []
        for file_path in required_files:
            if not (base_path / file_path).exists():
                missing.append(file_path)

        if missing:
            print(f"  ❌ Missing files: {missing}")
            return False

        print(f"  ✅ All {len(required_files)} required files exist")
        return True
    except Exception as e:
        print(f"  ❌ File structure check failed: {e}")
        return False


def main():
    """Run all verification tests."""
    print("=" * 60)
    print("Decorator-Based RL Environment Framework Verification")
    print("=" * 60)

    tests = [
        ("File Structure", verify_file_structure),
        ("Imports", verify_imports),
        ("Environment Registration", verify_environment_registration),
        ("Decorator Validation", verify_decorator_validation),
        ("Example Environments", verify_example_environments),
        ("Environment Definition", verify_environment_definition),
        ("Server Creation", verify_server_creation),
    ]

    results = []
    for name, test_func in tests:
        result = test_func()
        results.append((name, result))

    print("\n" + "=" * 60)
    print("Verification Summary")
    print("=" * 60)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {name}")

    print(f"\nResult: {passed}/{total} tests passed")

    if passed == total:
        print("\n🎉 All verifications passed! Framework is ready to use.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} verification(s) failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
