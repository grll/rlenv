# DSL-based RL Environment Framework - Usage Guide

This guide provides detailed examples of how to use the DSL-based RL environment framework.

## Table of Contents

1. [Basic Usage](#basic-usage)
2. [DSL Syntax](#dsl-syntax)
3. [Programmatic API](#programmatic-api)
4. [CLI Usage](#cli-usage)
5. [Advanced Patterns](#advanced-patterns)
6. [HTTP API](#http-api)

## Basic Usage

### Creating Your First Environment

1. **Create a task dataset** (`tasks.jsonl`):

```jsonl
{"id": "1", "prompt": "Write a function to add two numbers", "metadata": {"language": "python"}}
{"id": "2", "prompt": "Implement binary search", "metadata": {"language": "python"}}
```

2. **Define environment** (`my_env.dsl`):

```
env simple_code:
    max_turns: 5

    runtime:
        type: docker
        image: "python:3.11"

    dataset:
        from: jsonl("tasks.jsonl")

    reset:
        prompt: |
            Solve this problem:
            {{ task.prompt }}

    step:
        on extract_code(action, "python"):
            observation: "Code received: " + matched[:50]
            reward: 1.0
            done: true

        default:
            observation: "Please provide code"
            done: false
```

3. **Run it**:

```bash
rlenv-dsl run my_env.dsl
```

## DSL Syntax

### Environment Declaration

```
env <name>:
    max_turns: <integer>
    runtime: <runtime_section>
    dataset: <dataset_section>
    reset: <reset_section>
    step: <step_section>
    score: <score_expression>  # optional
```

### Runtime Section

**Simple Docker:**
```
runtime:
    type: docker
    image: "python:3.11"
```

**Conditional Docker:**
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

**Docker Compose:**
```
runtime:
    type: compose
    compose_file: "docker-compose.yml"
    main_service: "app"
```

**Template Variables in Runtime:**
```
runtime:
    type: compose
    compose_file: "compose/{{ task.metadata.stack }}.yml"
    main_service: "{{ task.metadata.service }}"
```

### Dataset Section

**JSONL File:**
```
dataset:
    from: jsonl("tasks.jsonl")
```

**HuggingFace Dataset:**
```
dataset:
    from: hf("username/dataset-name")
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
        metadata: {
            language: item.lang,
            difficulty: item.level
        }
    }
```

### Reset Section

**Simple Prompt:**
```
reset:
    prompt: "{{ task.prompt }}"
```

**Multi-line Template:**
```
reset:
    prompt: |
        You are a {{ task.metadata.role }}.

        Task: {{ task.prompt }}

        Instructions:
        - Follow best practices
        - Test your solution
        - Explain your approach

        Runtime: {{ runtime.main_url }}
```

### Step Section

**Simple Handler:**
```
step:
    default:
        observation: "Action received"
        reward: 0.0
        done: false
```

**Pattern Matching:**
```
step:
    on extract_code(action, "python"):
        observation: "Code: " + matched
        reward: 1.0
        done: true

    on contains(action, "quit"):
        observation: "Goodbye"
        done: true

    default:
        observation: "Unknown action"
        done: false
```

**With HTTP Calls:**
```
step:
    on extract_code(action, "python"):
        response = http_post(runtime.main_url + "/execute", {
            "code": matched,
            "language": "python"
        })
        observation: response.json().output
        reward: 1.0 if response.json().success else 0.0
        done: response.json().success
```

**Regex Matching:**
```
step:
    on regex_match(action, r"CLICK: (.+)"):
        response = http_post(runtime.main_url + "/click", {
            "selector": matched[1]
        })
        observation: "Clicked: " + matched[1]
        done: false

    on regex_match(action, r"ASSERT: (.+)"):
        result = eval_assertion(matched[1], state)
        observation: "Pass" if result else "Fail"
        reward: 1.0 if result else 0.0
        done: result
```

### Score Section

**Simple Score:**
```
score:
    trajectory.total_reward
```

**Average Reward:**
```
score:
    trajectory.total_reward / len(trajectory.steps)
```

**Custom Scoring:**
```
score:
    (trajectory.total_reward / len(trajectory.steps)) * (1.0 if trajectory.success else 0.5)
```

## Programmatic API

### Basic Environment Creation

```python
from rlenv_dsl_based import create_env

# Load from file
env = create_env("my_env.dsl")
env.load_tasks()

# Reset
reset_result = env.reset()
print(reset_result.observation)

# Step
result = env.step("my action")
print(f"Obs: {result.observation}")
print(f"Reward: {result.reward}")
print(f"Done: {result.done}")
```

### Inline DSL

```python
from rlenv_dsl_based import parse_dsl

dsl_code = """
env inline_env:
    max_turns: 3
    runtime:
        type: docker
        image: "python:3.11"
    dataset:
        from: jsonl("tasks.jsonl")
    reset:
        prompt: "{{ task.prompt }}"
    step:
        default:
            observation: "OK"
            done: true
"""

env = parse_dsl(dsl_code)
env.load_tasks()
```

### Using with an Agent

```python
from rlenv_dsl_based import create_env

env = create_env("my_env.dsl")
env.load_tasks()

# Define agent
def my_agent(observation):
    """Simple agent that returns an action based on observation."""
    # Your agent logic here
    if "code" in observation.lower():
        return "```python\nprint('hello')\n```"
    return "help"

# Run single episode
trajectory = env.run_episode(my_agent)
print(f"Reward: {trajectory.total_reward}")
print(f"Steps: {len(trajectory.steps)}")
```

### Collecting Trajectories

```python
from rlenv_dsl_based import create_env

env = create_env("my_env.dsl")
env.load_tasks()

# Simple agent
def agent(obs):
    return "some action"

# Collect multiple episodes
trajectories = env.collect_trajectories(
    agent=agent,
    num_episodes=10
)

# Analyze trajectories
for i, traj in enumerate(trajectories):
    print(f"Episode {i}: reward={traj.total_reward}, steps={len(traj.steps)}")
```

### Context Manager

```python
from rlenv_dsl_based import create_env

# Automatic cleanup
with create_env("my_env.dsl") as env:
    env.load_tasks()
    reset_result = env.reset()
    result = env.step("action")
    # Resources cleaned up automatically
```

## CLI Usage

### Running Environments

```bash
# Interactive mode
rlenv-dsl run my_env.dsl

# Specific task
rlenv-dsl run my_env.dsl --task-id task-123

# Serve via HTTP
rlenv-dsl run my_env.dsl --serve

# Custom host/port
rlenv-dsl run my_env.dsl --serve --host localhost --port 9000
```

### Validation

```bash
# Validate DSL syntax
rlenv-dsl validate my_env.dsl

# Show environment info
rlenv-dsl info my_env.dsl
```

### Creating Templates

```bash
# Create new environment
rlenv-dsl create my_new_env -o my_new_env.dsl

# Show grammar
rlenv-dsl grammar
```

## Advanced Patterns

### Multi-Language Code Execution

```
env polyglot_code:
    max_turns: 5

    runtime:
        type: docker
        when task.metadata.language == "python":
            image: "python:3.11"
        when task.metadata.language == "javascript":
            image: "node:20"
        when task.metadata.language == "rust":
            image: "rust:1.75"
        when task.metadata.language == "go":
            image: "golang:1.21"
        default:
            image: "python:3.11"

    dataset:
        from: jsonl("code_tasks.jsonl")
        filter: task.difficulty != "expert"

    reset:
        prompt: |
            Language: {{ task.metadata.language }}
            Problem: {{ task.prompt }}

            Write code to solve this.

    step:
        on extract_code(action, task.metadata.language):
            response = http_post(runtime.main_url + "/execute", {
                "code": matched,
                "language": task.metadata.language,
                "tests": task.metadata.tests
            })
            observation: response.json().output
            reward: float(response.json().tests_passed) / float(response.json().total_tests)
            done: response.json().all_passed

        default:
            observation: "Provide code in a code block"
            reward: -0.01
            done: false

    score:
        trajectory.total_reward
```

### Web Application Testing

```
env web_qa:
    max_turns: 15

    runtime:
        type: compose
        compose_file: "compose/{{ task.metadata.stack }}.yml"
        main_service: "app"

    dataset:
        from: hf("my_org/web_scenarios")
        transform: {
            id: item.scenario_id,
            prompt: item.description,
            metadata: {
                stack: item.tech_stack,
                assertions: item.test_cases
            }
        }

    reset:
        prompt: |
            Test Scenario: {{ task.prompt }}

            Application: {{ runtime.main_url }}

            Commands:
            - GET <path>
            - POST <path> <json>
            - ASSERT <condition>
            - SCREENSHOT <name>

    step:
        on regex_match(action, r"GET (.+)"):
            response = http_get(runtime.main_url + matched[1])
            observation: "Status: " + str(response.status_code) + ", Body: " + response.text[:100]
            done: false

        on regex_match(action, r"POST (.+) (.+)"):
            data = json_parse(matched[2])
            response = http_post(runtime.main_url + matched[1], data)
            observation: "Status: " + str(response.status_code)
            done: false

        on regex_match(action, r"ASSERT (.+)"):
            result = eval_assertion(matched[1], state)
            observation: "Assertion " + ("passed" if result else "failed")
            reward: 1.0 if result else -0.5
            done: false

        default:
            observation: "Unknown command"
            done: false

    score:
        trajectory.total_reward / len(task.metadata.assertions)
```

### Dataset Composition

```
dataset:
    from: hf("my_org/base_dataset")
    filter: item.split == "train" and item.difficulty in ["easy", "medium"]
    transform: {
        id: item.problem_id,
        prompt: item.description + "\n\nConstraints: " + str(item.constraints),
        metadata: {
            language: item.lang,
            difficulty: item.difficulty,
            tags: item.tags,
            test_cases: item.tests
        },
        expected_output: item.solution
    }
```

## HTTP API

### Starting the Server

```bash
rlenv-dsl run my_env.dsl --serve --port 8080
```

### API Endpoints

**Get Environment Info:**
```bash
curl http://localhost:8080/info
```

**Reset:**
```bash
curl -X POST http://localhost:8080/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "task-001"}'
```

**Step:**
```bash
curl -X POST http://localhost:8080/step \
  -H "Content-Type: application/json" \
  -d '{"action": "my action"}'
```

**Get Trajectory:**
```bash
curl http://localhost:8080/trajectory
```

**Cleanup:**
```bash
curl -X POST http://localhost:8080/cleanup
```

### Using from Python

```python
import requests

BASE_URL = "http://localhost:8080"

# Reset
response = requests.post(f"{BASE_URL}/reset")
observation = response.json()["observation"]

# Step
response = requests.post(
    f"{BASE_URL}/step",
    json={"action": "my action"}
)
result = response.json()

print(f"Obs: {result['observation']}")
print(f"Reward: {result['reward']}")
print(f"Done: {result['done']}")

# Get trajectory
response = requests.get(f"{BASE_URL}/trajectory")
trajectory = response.json()
print(f"Total reward: {trajectory['total_reward']}")
```

## Tips and Best Practices

1. **Start Simple**: Begin with a minimal DSL and add complexity incrementally
2. **Test Incrementally**: Use `rlenv-dsl validate` to check your DSL as you develop
3. **Use Templates**: Leverage Jinja2 templates in prompts for dynamic content
4. **Pattern Matching**: Order handlers from most specific to least specific
5. **Error Handling**: Include default handlers to catch unexpected actions
6. **Resource Cleanup**: Always use context managers or cleanup methods
7. **Scoring**: Design score functions that align with your training objectives
8. **Testing**: Test environments in isolation before integrating with LLM training

## Troubleshooting

**DSL Parse Errors:**
- Check indentation (use consistent spaces)
- Verify all required sections are present
- Use `rlenv-dsl validate` to identify issues

**Runtime Errors:**
- Ensure Docker is running
- Check that images are available
- Verify network connectivity for HTTP calls

**Dataset Issues:**
- Confirm file paths are correct
- Check JSONL format (one JSON object per line)
- Verify HuggingFace dataset names

**Expression Errors:**
- Use simple Python expressions
- Avoid complex logic in DSL
- Test expressions with small examples first
