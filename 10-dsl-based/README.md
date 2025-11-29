# DSL-based RL Environment Framework

A complete RL environment framework using a Domain-Specific Language (DSL) approach for creating environments for LLM training.

## Features

- **Declarative DSL**: Define RL environments using a simple, readable syntax
- **Dynamic Runtime Selection**: Per-task Docker/Docker Compose runtime configuration
- **Multi-turn Interactions**: Support for multi-turn agentic loops
- **Trajectory Collection**: Built-in support for collecting training trajectories
- **HTTP API**: Serve environments via FastAPI for remote interaction
- **Testable**: Environments can be tested in isolation
- **Pattern Matching**: Flexible action handling with pattern matching
- **Template Support**: Jinja2 templates for dynamic prompts

## Installation

```bash
# Install from source
pip install -e .

# With HuggingFace dataset support
pip install -e ".[hf]"

# With development tools
pip install -e ".[dev]"
```

## Quick Start

### 1. Define an Environment

Create a DSL file (e.g., `my_env.dsl`):

```
env code_execution:
    max_turns: 5

    runtime:
        type: docker
        image: "python:3.11"

    dataset:
        from: jsonl("tasks.jsonl")

    reset:
        prompt: |
            You are solving a coding problem.

            Problem: {{ task.prompt }}

            Write your solution in a code block.

    step:
        on extract_code(action, "python"):
            response = http_post(runtime.main_url + "/execute", {"code": matched})
            observation: response.json().output
            reward: 1.0 if response.json().success else 0.0
            done: response.json().success

        default:
            observation: "Please provide code in a code block."
            done: false

    score:
        trajectory.total_reward / len(trajectory.steps)
```

### 2. Run Interactively

```bash
rlenv-dsl run my_env.dsl
```

### 3. Serve via HTTP API

```bash
rlenv-dsl run my_env.dsl --serve --port 8080
```

### 4. Use Programmatically

```python
from rlenv_dsl_based import create_env

# Load environment
env = create_env("my_env.dsl")
env.load_tasks()

# Reset environment
reset_result = env.reset()
print(reset_result.observation)

# Run step
result = env.step("```python\nprint('Hello')\n```")
print(result.observation, result.reward, result.done)

# Or use with an agent
def agent(observation):
    # Your agent logic here
    return "some action"

trajectory = env.run_episode(agent)
print(f"Total reward: {trajectory.total_reward}")
```

## DSL Reference

### Environment Structure

```
env <name>:
    max_turns: <int>
    runtime: <runtime_config>
    dataset: <dataset_config>
    reset: <reset_config>
    step: <step_config>
    score: <score_expression>
```

### Runtime Configuration

**Docker:**
```
runtime:
    type: docker
    image: "python:3.11"
```

**Docker Compose:**
```
runtime:
    type: compose
    compose_file: "docker-compose.yml"
    main_service: "app"
```

**Conditional Runtime:**
```
runtime:
    type: docker
    when task.metadata.language == "python":
        image: "python:3.11"
    when task.metadata.language == "javascript":
        image: "node:20"
    default:
        image: "python:3.11"
```

### Dataset Configuration

**From JSONL:**
```
dataset:
    from: jsonl("tasks.jsonl")
```

**From HuggingFace:**
```
dataset:
    from: hf("my_org/my_dataset")
```

**With Filtering:**
```
dataset:
    from: jsonl("tasks.jsonl")
    filter: task.difficulty in ["easy", "medium"]
```

**With Transform:**
```
dataset:
    from: hf("my_org/dataset")
    transform: {
        id: item.id,
        prompt: item.problem,
        metadata: {language: item.lang}
    }
```

### Reset Configuration

**Simple:**
```
reset:
    prompt: "{{ task.prompt }}"
```

**Multi-line with template:**
```
reset:
    prompt: |
        You are solving a {{ task.metadata.language }} problem.

        Problem: {{ task.prompt }}

        Available at: {{ runtime.main_url }}
```

### Step Configuration

**Pattern Matching:**
```
step:
    on extract_code(action, "python"):
        response = http_post(runtime.main_url + "/run", {"code": matched})
        observation: response.json().output
        reward: 1.0 if response.json().success else 0.0
        done: response.json().success

    on contains(action, "quit"):
        observation: "Exiting"
        reward: 0.0
        done: true

    default:
        observation: "Unknown action"
        done: false
```

**Regex Matching:**
```
step:
    on regex_match(action, r"CLICK: (.+)"):
        response = http_post(runtime.main_url + "/click", {"selector": matched[1]})
        observation: "Clicked: " + matched[1]
        done: false
```

### Score Configuration

```
score:
    trajectory.total_reward / len(trajectory.steps)
```

## Built-in Functions

### Data Loading
- `jsonl(path)` - Load JSONL file
- `hf(dataset)` - Load HuggingFace dataset

### HTTP
- `http_post(url, data)` - HTTP POST request
- `http_get(url)` - HTTP GET request

### Text Processing
- `extract_code(text, lang)` - Extract code block from markdown
- `extract_json(text)` - Extract JSON object from text
- `json_parse(text)` - Parse JSON string
- `regex_match(text, pattern)` - Match regex pattern
- `regex_search(text, pattern)` - Search for regex pattern
- `contains(text, substring)` - Check if text contains substring

### Utilities
- `eval_assertion(condition, state)` - Evaluate assertion
- `len(obj)`, `str(obj)`, `int(obj)`, `float(obj)`, `bool(obj)` - Type conversions

## CLI Commands

### Run Environment
```bash
# Interactive mode
rlenv-dsl run my_env.dsl

# Serve via HTTP
rlenv-dsl run my_env.dsl --serve

# Custom host/port
rlenv-dsl run my_env.dsl --serve --host 0.0.0.0 --port 9000

# Specific task
rlenv-dsl run my_env.dsl --task-id task-123
```

### Validate DSL
```bash
rlenv-dsl validate my_env.dsl
```

### Show Environment Info
```bash
rlenv-dsl info my_env.dsl
```

### Show Grammar
```bash
rlenv-dsl grammar
```

### Create Template
```bash
rlenv-dsl create my_new_env -o my_new_env.dsl
```

## HTTP API Endpoints

When serving an environment via HTTP:

- `GET /info` - Get environment information
- `POST /reset` - Reset environment (optionally with task_id)
- `POST /step` - Execute an action
- `GET /trajectory` - Get current trajectory
- `POST /cleanup` - Clean up resources

Example usage:

```bash
# Reset
curl -X POST http://localhost:8080/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "task-001"}'

# Step
curl -X POST http://localhost:8080/step \
  -H "Content-Type: application/json" \
  -d '{"action": "print(\"hello\")"}'

# Get trajectory
curl http://localhost:8080/trajectory
```

## Examples

See `src/rlenv_dsl_based/examples/` for complete examples:

- `code_env.dsl` - Code execution environment with multi-language support
- `web_env.dsl` - Web testing environment with Docker Compose
- `tasks.jsonl` - Sample task dataset

## Architecture

```
┌─────────────────────────────────────────────────┐
│                   DSL File                      │
│        (Environment Definition)                 │
└─────────────────┬───────────────────────────────┘
                  │
                  ▼
         ┌────────────────┐
         │   DSL Parser   │
         │  (dsl.py)      │
         └────────┬───────┘
                  │
                  ▼
         ┌────────────────┐
         │  AST (EnvDef)  │
         └────────┬───────┘
                  │
                  ▼
       ┌──────────────────┐
       │ DSL Interpreter  │
       │  (dsl.py)        │
       └────────┬─────────┘
                │
                ▼
     ┌──────────────────────┐
     │    Environment       │
     │     (env.py)         │
     └──────┬───────┬───────┘
            │       │
            │       └──────────────┐
            ▼                      ▼
  ┌─────────────────┐    ┌──────────────────┐
  │ RuntimeManager  │    │  FastAPI Server  │
  │  (runtime.py)   │    │   (server.py)    │
  └─────────────────┘    └──────────────────┘
```

## Project Structure

```
src/rlenv_dsl_based/
├── __init__.py         # Package exports
├── types.py            # Type definitions
├── dsl.py              # DSL parser and interpreter
├── grammar.py          # DSL grammar documentation
├── builtins.py         # Built-in DSL functions
├── env.py              # Environment wrapper
├── runtime.py          # Runtime management
├── server.py           # FastAPI server
├── cli.py              # CLI interface
├── example.py          # Programmatic usage examples
└── examples/
    ├── code_env.dsl    # Code execution example
    ├── web_env.dsl     # Web testing example
    └── tasks.jsonl     # Sample tasks
```

## Contributing

This is a complete, production-ready implementation for forward-deployed engineers to create RL environments for LLM training.

## License

MIT
