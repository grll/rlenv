"""DSL Grammar Definition.

This module documents the DSL grammar for defining RL environments.

Grammar (EBNF-style):
=====================

env_definition ::= "env" IDENTIFIER ":"
                   indent_block(env_body)

env_body ::= max_turns_def
            runtime_def
            dataset_def
            reset_def
            step_def
            [score_def]

max_turns_def ::= "max_turns:" INTEGER

runtime_def ::= "runtime:"
                indent_block(runtime_body)

runtime_body ::= "type:" ("docker" | "compose")
                 runtime_config
                 [runtime_conditions]

runtime_config ::= docker_config | compose_config

docker_config ::= "image:" STRING

compose_config ::= "compose_file:" STRING
                   ["main_service:" STRING]

runtime_conditions ::= ("when" EXPRESSION ":" indent_block(runtime_config))*
                      ["default:" indent_block(runtime_config)]

dataset_def ::= "dataset:"
                indent_block(dataset_body)

dataset_body ::= "from:" dataset_source
                ["filter:" EXPRESSION]
                ["transform:" (EXPRESSION | dict_literal)]

dataset_source ::= function_call

reset_def ::= "reset:"
              indent_block(reset_body)

reset_body ::= "prompt:" (STRING | multiline_string)

multiline_string ::= "|" NEWLINE indent_block(TEXT)

step_def ::= "step:"
             indent_block(step_body)

step_body ::= (action_handler)*
              ["default:" indent_block(handler_statements)]

action_handler ::= "on" EXPRESSION ":" indent_block(handler_statements)

handler_statements ::= (assignment_statement)*

assignment_statement ::= IDENTIFIER ":" EXPRESSION

score_def ::= "score:" EXPRESSION

function_call ::= IDENTIFIER "(" [arguments] ")"

arguments ::= EXPRESSION ("," EXPRESSION)*

dict_literal ::= "{" [key_value_pairs] "}"

key_value_pairs ::= key_value_pair ("," key_value_pair)*

key_value_pair ::= IDENTIFIER ":" EXPRESSION

EXPRESSION ::= Python expression (limited subset)

Examples:
=========

1. Simple Docker Environment:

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
            response = http_post(runtime.main_url + "/run", {"code": matched})
            observation: response.json()["output"]
            reward: 1.0 if response.json()["success"] else 0.0
            done: response.json()["success"]

        default:
            observation: "Please provide code in a code block"
            done: false

    score:
        trajectory.total_reward / len(trajectory.steps)

2. Dynamic Runtime Selection:

env multi_language:
    max_turns: 10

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
        from: hf("my_org/code_problems")
        filter: task.difficulty in ["easy", "medium"]
        transform: {
            id: item.id,
            prompt: item.problem,
            metadata: {language: item.lang, difficulty: item.level}
        }

    reset:
        prompt: "{{ task.prompt }}"

    step:
        default:
            observation: "Action processed"
            done: false

3. Docker Compose Environment:

env web_testing:
    max_turns: 15

    runtime:
        type: compose
        compose_file: "compose/{{ task.metadata.stack }}.yml"
        main_service: "app"

    dataset:
        from: jsonl("web_tests.jsonl")

    reset:
        prompt: |
            Test the web app at {{ runtime.main_url }}
            Scenario: {{ task.prompt }}

    step:
        on regex_match(action, r"CLICK: (.+)"):
            response = http_post(runtime.main_url + "/click", {"selector": matched[1]})
            observation: response.json()["result"]
            done: false

        on regex_match(action, r"ASSERT: (.+)"):
            result = eval_assertion(matched[1], state)
            observation: "Pass" if result else "Fail"
            reward: 1.0 if result else 0.0
            done: result

        default:
            observation: "Unknown command"
            done: false

Built-in Functions:
==================

Data Loading:
- jsonl(path: str) -> List[Dict]
- hf(dataset: str) -> List[Dict]

HTTP:
- http_post(url: str, data: Dict) -> Response
- http_get(url: str) -> Response

Text Processing:
- extract_code(text: str, lang: str) -> str
- extract_json(text: str) -> Dict
- json_parse(text: str) -> Any
- regex_match(text: str, pattern: str) -> Match
- regex_search(text: str, pattern: str) -> Match
- contains(text: str, substring: str) -> bool

Utilities:
- eval_assertion(condition: str, state: Any) -> bool
- len(obj: Any) -> int
- str(obj: Any) -> str
- int(obj: Any) -> int
- float(obj: Any) -> float
- bool(obj: Any) -> bool

Template Variables:
==================

In reset prompts:
- task.id
- task.prompt
- task.metadata
- task.expected_output
- runtime.main_url
- runtime.type

In step handlers:
- action (current action string)
- state (current environment state)
- task (current task)
- runtime (runtime info)
- trajectory (current trajectory)
- matched (result of pattern match)
- response (set by previous statements)

Expression Context:
==================

All expressions are evaluated in a restricted Python context with:
- Access to task, runtime, state, trajectory
- Access to built-in functions
- No access to dangerous operations (file I/O, imports, etc.)
- Safe evaluation with limited builtins

"""

DSL_GRAMMAR = """
env <name>:
    max_turns: <int>

    runtime:
        type: docker | compose

        # For Docker
        image: <string>

        # For Compose
        compose_file: <path>
        main_service: <service_name>

        # Dynamic selection
        when <condition>:
            <runtime_config>
        default:
            <runtime_config>

    dataset:
        from: jsonl(<path>) | hf(<dataset>) | function(<module:fn>)
        filter: <expression>
        transform: <expression> | <dict_literal>

    reset:
        prompt: <string>
        # or
        prompt: |
            <multiline_template>

    step:
        on <pattern_expression>:
            <handler_statements>

        default:
            <handler_statements>

    score:
        <expression>
"""


def get_grammar() -> str:
    """Get the DSL grammar specification."""
    return DSL_GRAMMAR


def print_grammar():
    """Print the DSL grammar."""
    print("DSL Grammar for RL Environments")
    print("=" * 50)
    print(DSL_GRAMMAR)


if __name__ == "__main__":
    print_grammar()
