#!/usr/bin/env python3
"""Verification script for the config-driven RL environment framework."""

import sys
from pathlib import Path


def verify_imports():
    """Verify that all modules can be imported."""
    print("=" * 80)
    print("Verifying imports...")
    print("=" * 80)

    try:
        # Import main package
        import rlenv_config_driven
        print(f"✓ rlenv_config_driven v{rlenv_config_driven.__version__}")

        # Import key components
        from rlenv_config_driven import (
            ConfigDrivenEnv,
            load_env_config,
            create_env_from_config,
            RuntimeManager,
            TemplateEngine,
        )
        print("✓ All main components imported successfully")

        # Import types
        from rlenv_config_driven.types import (
            TaskDict,
            TrajectoryDict,
            RuntimeType,
            DatasetType,
            StepType,
        )
        print("✓ Type definitions imported successfully")

        # Import schemas
        from rlenv_config_driven.schema import (
            EnvConfigSchema,
            RuntimeConfigSchema,
            DatasetConfigSchema,
        )
        print("✓ Schema definitions imported successfully")

        return True

    except Exception as e:
        print(f"✗ Import failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_config_loading():
    """Verify that config files can be loaded."""
    print("\n" + "=" * 80)
    print("Verifying config loading...")
    print("=" * 80)

    try:
        from rlenv_config_driven import load_env_config

        config_path = Path(__file__).parent / "example_config.yaml"

        if not config_path.exists():
            print(f"✗ Config file not found: {config_path}")
            return False

        config = load_env_config(str(config_path))
        print(f"✓ Config loaded: {config.name}")
        print(f"  - Max turns: {config.max_turns}")
        print(f"  - Runtime type: {config.runtime.type}")
        print(f"  - Dataset type: {config.dataset.type}")
        print(f"  - Step type: {config.step.type}")
        print(f"  - Scoring type: {config.scoring.type}")

        return True

    except Exception as e:
        print(f"✗ Config loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_dataset_loading():
    """Verify that datasets can be loaded."""
    print("\n" + "=" * 80)
    print("Verifying dataset loading...")
    print("=" * 80)

    try:
        from rlenv_config_driven import load_env_config, load_dataset

        config_path = Path(__file__).parent / "example_config.yaml"
        config = load_env_config(str(config_path))

        tasks = load_dataset(config)
        print(f"✓ Dataset loaded: {len(tasks)} tasks")

        if tasks:
            task = tasks[0]
            print(f"  - First task ID: {task.get('id')}")
            print(f"  - First task prompt: {task.get('prompt', 'N/A')[:50]}...")

        return True

    except Exception as e:
        print(f"✗ Dataset loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_template_engine():
    """Verify template engine functionality."""
    print("\n" + "=" * 80)
    print("Verifying template engine...")
    print("=" * 80)

    try:
        from rlenv_config_driven import TemplateEngine

        engine = TemplateEngine()

        # Test basic rendering
        template = "Hello {{ name }}!"
        result = engine.render(template, {"name": "World"})
        assert result == "Hello World!", f"Expected 'Hello World!', got '{result}'"
        print("✓ Basic template rendering works")

        # Test conditional
        template = "{% if show %}Visible{% endif %}"
        result = engine.render(template, {"show": True})
        assert result == "Visible", f"Expected 'Visible', got '{result}'"
        print("✓ Conditional rendering works")

        # Test expression evaluation
        result = engine.evaluate_expression("2 + 2", {})
        assert result == 4, f"Expected 4, got {result}"
        print("✓ Expression evaluation works")

        # Test reward computation
        reward_rules = [
            {"when": "score > 0.9", "reward": 1.0},
            {"when": "score > 0.5", "reward": 0.5},
            {"reward": 0.0}
        ]
        reward = engine.compute_reward(reward_rules, {"score": 0.95})
        assert reward == 1.0, f"Expected 1.0, got {reward}"
        print("✓ Reward computation works")

        return True

    except Exception as e:
        print(f"✗ Template engine verification failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_environment_creation():
    """Verify environment can be created."""
    print("\n" + "=" * 80)
    print("Verifying environment creation...")
    print("=" * 80)

    try:
        from rlenv_config_driven import load_env_config, create_env_from_config

        config_path = Path(__file__).parent / "example_config.yaml"
        config = load_env_config(str(config_path))

        env = create_env_from_config(config)
        print(f"✓ Environment created: {config.name}")
        print(f"  - Tasks loaded: {len(env.tasks)}")
        print(f"  - Max turns: {config.max_turns}")

        # Clean up
        env.close()
        print("✓ Environment closed successfully")

        return True

    except Exception as e:
        print(f"✗ Environment creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_schema_validation():
    """Verify schema validation works."""
    print("\n" + "=" * 80)
    print("Verifying schema validation...")
    print("=" * 80)

    try:
        from rlenv_config_driven.schema import (
            EnvConfigSchema,
            RuntimeConfigSchema,
            DatasetConfigSchema,
            ResetConfigSchema,
            StepConfigSchema,
        )

        # Valid config
        config = EnvConfigSchema(
            name="test",
            max_turns=5,
            runtime=RuntimeConfigSchema(type="local"),
            dataset=DatasetConfigSchema(type="jsonl", path="test.jsonl"),
            reset=ResetConfigSchema(prompt_template="Test"),
            step=StepConfigSchema(type="http", endpoint="/test"),
        )
        print("✓ Valid config passes validation")

        # Invalid config - missing required field
        try:
            invalid_config = EnvConfigSchema(
                name="test",
                runtime=RuntimeConfigSchema(type="docker"),  # Missing image
                dataset=DatasetConfigSchema(type="jsonl", path="test.jsonl"),
                reset=ResetConfigSchema(prompt_template="Test"),
                step=StepConfigSchema(type="http", endpoint="/test"),
            )
            print("✗ Invalid config should have failed validation")
            return False
        except Exception:
            print("✓ Invalid config correctly rejected")

        return True

    except Exception as e:
        print(f"✗ Schema validation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all verification tests."""
    print("\n" + "=" * 80)
    print("CONFIG-DRIVEN RL ENVIRONMENT FRAMEWORK VERIFICATION")
    print("=" * 80 + "\n")

    results = []

    results.append(("Import verification", verify_imports()))
    results.append(("Config loading", verify_config_loading()))
    results.append(("Dataset loading", verify_dataset_loading()))
    results.append(("Template engine", verify_template_engine()))
    results.append(("Environment creation", verify_environment_creation()))
    results.append(("Schema validation", verify_schema_validation()))

    # Summary
    print("\n" + "=" * 80)
    print("VERIFICATION SUMMARY")
    print("=" * 80)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")

    print("\n" + "=" * 80)
    print(f"Results: {passed}/{total} tests passed")
    print("=" * 80 + "\n")

    if passed == total:
        print("🎉 All verifications passed! The framework is ready to use.")
        return 0
    else:
        print("⚠️  Some verifications failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
