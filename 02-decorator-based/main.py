"""Main entry point for the decorator-based RL environment framework."""

import sys
from pathlib import Path

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent / "src"))

from rlenv_decorator_based import list_environments, run_server
from rlenv_decorator_based.example import run_example


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Decorator-based RL Environment Framework"
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # List environments command
    list_parser = subparsers.add_parser("list", help="List registered environments")

    # Run example command
    example_parser = subparsers.add_parser("example", help="Run the example environment")

    # Server command
    server_parser = subparsers.add_parser("server", help="Start the API server")
    server_parser.add_argument(
        "--env", type=str, help="Specific environment to serve (optional)"
    )
    server_parser.add_argument(
        "--host", type=str, default="0.0.0.0", help="Host to bind to"
    )
    server_parser.add_argument(
        "--port", type=int, default=8000, help="Port to bind to"
    )
    server_parser.add_argument(
        "--reload", action="store_true", help="Enable auto-reload"
    )

    args = parser.parse_args()

    if args.command == "list":
        # Import example environments to register them
        import rlenv_decorator_based.example

        envs = list_environments()
        if envs:
            print("Registered environments:")
            for env_name in envs:
                print(f"  - {env_name}")
        else:
            print("No environments registered")

    elif args.command == "example":
        print("Running example environment...")
        print("=" * 60)
        run_example()

    elif args.command == "server":
        # Import example environments to register them
        import rlenv_decorator_based.example

        print(f"Starting server on {args.host}:{args.port}")
        print(f"Registered environments: {list_environments()}")
        run_server(
            env_name=args.env,
            host=args.host,
            port=args.port,
            reload=args.reload,
        )

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
