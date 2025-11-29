"""
Main entry point for the rlenv_mixin_composition package.

Usage:
    python -m rlenv_mixin_composition [command]

Commands:
    examples - Show example environments
    serve <env_name> - Start server for an environment
    info - Show package information
"""

import sys
import argparse


def show_examples():
    """Show example environments."""
    from .example import (
        PythonCodeEnv,
        MultiLangCodeEnv,
        WebTestingEnv,
        MathEnv,
        AdaptiveCodeEnv,
        CodeReviewEnv,
        CustomPythonEnv,
    )

    print("\n" + "=" * 60)
    print("Example Environments")
    print("=" * 60 + "\n")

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

        print(f"{env.name}:")
        print(f"  Class: {env_class.__name__}")
        print(f"  Mixins: {', '.join(mixins)}")
        print(f"  Max turns: {env.max_turns}")
        print()


def show_info():
    """Show package information."""
    from . import __version__

    print("\n" + "=" * 60)
    print("RL Environment Framework - Mixin Composition")
    print("=" * 60 + "\n")

    print(f"Version: {__version__}")
    print("\nAvailable Mixins:")

    print("\nRuntime Mixins:")
    print("  - DockerRuntimeMixin")
    print("  - DynamicDockerRuntimeMixin")
    print("  - ComposeRuntimeMixin")
    print("  - DynamicComposeRuntimeMixin")
    print("  - HybridRuntimeMixin")
    print("  - ResourceScalingMixin")

    print("\nDataset Mixins:")
    print("  - JSONLDatasetMixin")
    print("  - HuggingFaceDatasetMixin")
    print("  - GeneratedDatasetMixin")
    print("  - CSVDatasetMixin")
    print("  - DirectoryDatasetMixin")
    print("  - CombinedDatasetMixin")
    print("  - FilteredDatasetMixin")

    print("\nStep Mixins:")
    print("  - HTTPStepMixin")
    print("  - CodeExecutionMixin")
    print("  - MultiTurnConversationMixin")
    print("  - ToolCallingMixin")
    print("  - FileSystemMixin")
    print("  - TestRunnerMixin")

    print("\nScoring Mixins:")
    print("  - BinaryRewardMixin")
    print("  - SparseRewardMixin")
    print("  - ShapedRewardMixin")
    print("  - TestBasedRewardMixin")
    print("  - DenseRewardMixin")
    print("  - MultiObjectiveRewardMixin")
    print("  - LevenshteinRewardMixin")
    print("  - TimeBasedRewardMixin")
    print("  - HumanFeedbackRewardMixin")
    print("  - CompositeRewardMixin")

    print("\n" + "=" * 60 + "\n")


def serve_environment(env_name: str, host: str = "0.0.0.0", port: int = 8000):
    """Start server for an environment."""
    from .example import (
        PythonCodeEnv,
        MultiLangCodeEnv,
        MathEnv,
    )
    from .server import run_server

    env_map = {
        "python": PythonCodeEnv,
        "multilang": MultiLangCodeEnv,
        "math": MathEnv,
    }

    if env_name not in env_map:
        print(f"Error: Unknown environment '{env_name}'")
        print(f"Available: {', '.join(env_map.keys())}")
        return

    env_class = env_map[env_name]
    env = env_class()

    print(f"\nStarting server for {env.name}...")
    print(f"Host: {host}")
    print(f"Port: {port}")
    print(f"Mixins: {[c.__name__ for c in env_class.__mro__ if c.__name__.endswith('Mixin')]}")
    print("\nPress Ctrl+C to stop\n")

    run_server(env, host=host, port=port)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="RL Environment Framework - Mixin Composition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Examples command
    subparsers.add_parser("examples", help="Show example environments")

    # Info command
    subparsers.add_parser("info", help="Show package information")

    # Serve command
    serve_parser = subparsers.add_parser("serve", help="Start environment server")
    serve_parser.add_argument("env_name", help="Environment name (python, multilang, math)")
    serve_parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    serve_parser.add_argument("--port", type=int, default=8000, help="Port to bind to")

    args = parser.parse_args()

    if args.command == "examples":
        show_examples()
    elif args.command == "info":
        show_info()
    elif args.command == "serve":
        serve_environment(args.env_name, args.host, args.port)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
