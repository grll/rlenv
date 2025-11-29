# Decorator-Based RL Environment Framework

A complete RL environment framework for LLM training using a declarative decorator-based approach, similar to the Verifiers library pattern.

## Features

- **Declarative API**: Define environments using simple decorators
- **Dynamic Runtimes**: Per-task Docker/Docker Compose configurations
- **Multi-turn Episodes**: Support for agentic loops with state management
- **Trajectory Collection**: Automatic tracking and scoring of episodes
- **FastAPI Server**: Production-ready HTTP API for environment interaction
- **Registry System**: Automatic discovery and registration of environments
- **Middleware Support**: Extensible with custom middleware
- **Type Safety**: Full type annotations for better IDE support

## Installation

```bash
cd /home/user/rlenv/02-decorator-based
pip install -e .
```

## Quick Start

See `src/rlenv_decorator_based/example.py` for complete working examples.

## CLI Usage

```bash
# List registered environments
python main.py list

# Run the example
python main.py example

# Start API server
python main.py server --host 0.0.0.0 --port 8000
```

## Architecture

The framework consists of:
- `types.py` - Core type definitions
- `decorators.py` - Decorator system (@env, @runtime, @step, etc.)
- `registry.py` - Environment discovery and registration
- `runtime.py` - Docker/Compose runtime management
- `server.py` - FastAPI server for HTTP API
- `example.py` - Working examples

## License

MIT
