env code_execution:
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
        from: jsonl("tasks.jsonl")
        filter: task.difficulty in ["easy", "medium"]

    reset:
        prompt: |
            You are solving a {{ task.metadata.language }} coding problem.

            Problem: {{ task.prompt }}

            Write your solution in a code block.

    step:
        on extract_code(action, task.metadata.language):
            response = http_post(runtime.main_url + "/execute", {"code": matched, "language": task.metadata.language})
            observation: response.json().output
            reward: 1.0 if response.json().success else 0.0
            done: response.json().success

        default:
            observation: "Please provide code in a code block."
            reward: -0.1
            done: false

    score:
        trajectory.total_reward / len(trajectory.steps)
