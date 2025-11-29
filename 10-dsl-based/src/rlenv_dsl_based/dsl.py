"""DSL parser and interpreter."""

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from jinja2 import Template

from .types import Task, EnvState, StepResult
from .builtins import DSL_BUILTINS


@dataclass
class DSLNode:
    """Base AST node."""
    pass


@dataclass
class EnvDef(DSLNode):
    """Environment definition."""
    name: str
    max_turns: int
    runtime: "RuntimeDef"
    dataset: "DatasetDef"
    reset: "ResetDef"
    step: "StepDef"
    score: Optional["ScoreDef"] = None


@dataclass
class RuntimeDef(DSLNode):
    """Runtime configuration."""
    type: str  # "docker" | "compose"
    config: Dict[str, Any]
    conditions: List[tuple]  # List of (condition, config) tuples
    default_config: Dict[str, Any]


@dataclass
class DatasetDef(DSLNode):
    """Dataset configuration."""
    source: str  # Function call expression
    filter_expr: Optional[str] = None
    transform: Optional[str] = None


@dataclass
class ResetDef(DSLNode):
    """Reset behavior."""
    prompt_template: str


@dataclass
class StepDef(DSLNode):
    """Step behavior with action handlers."""
    handlers: List["ActionHandler"]
    default_handler: Optional["ActionHandler"] = None


@dataclass
class ActionHandler(DSLNode):
    """Action handler with pattern matching."""
    pattern: Optional[str]  # None for default handler
    statements: List[str]  # List of statements to execute


@dataclass
class ScoreDef(DSLNode):
    """Scoring function."""
    expression: str


class DSLParser:
    """Parse DSL text into AST."""

    def parse(self, text: str) -> EnvDef:
        """Parse DSL definition."""
        lines = text.split('\n')
        lines = [self._strip_comments(line) for line in lines]
        lines = [line for line in lines if line.strip()]  # Remove empty lines

        # Parse top-level env definition
        env_name = None
        max_turns = 10
        runtime = None
        dataset = None
        reset = None
        step = None
        score = None

        i = 0
        while i < len(lines):
            line = lines[i]
            indent = self._get_indent(line)
            stripped = line.strip()

            if stripped.startswith('env '):
                env_name = stripped[4:].rstrip(':').strip()
                i += 1
            elif stripped == 'max_turns:':
                i += 1
                max_turns = int(lines[i].strip())
                i += 1
            elif stripped == 'runtime:':
                runtime, i = self._parse_runtime(lines, i + 1)
            elif stripped == 'dataset:':
                dataset, i = self._parse_dataset(lines, i + 1)
            elif stripped == 'reset:':
                reset, i = self._parse_reset(lines, i + 1)
            elif stripped == 'step:':
                step, i = self._parse_step(lines, i + 1)
            elif stripped == 'score:':
                score, i = self._parse_score(lines, i + 1)
            else:
                i += 1

        if not env_name:
            raise ValueError("Environment name not found")

        return EnvDef(
            name=env_name,
            max_turns=max_turns,
            runtime=runtime or self._default_runtime(),
            dataset=dataset or self._default_dataset(),
            reset=reset or self._default_reset(),
            step=step or self._default_step(),
            score=score
        )

    def _parse_runtime(self, lines: List[str], start: int) -> tuple:
        """Parse runtime section."""
        runtime_type = "docker"
        config = {}
        conditions = []
        default_config = {}

        base_indent = self._get_indent(lines[start])
        i = start

        while i < len(lines):
            line = lines[i]
            indent = self._get_indent(line)

            if indent < base_indent:
                break

            if indent == base_indent:
                stripped = line.strip()

                if stripped.startswith('type:'):
                    runtime_type = stripped.split(':', 1)[1].strip()
                    i += 1
                elif stripped.startswith('image:'):
                    config['image'] = self._parse_value(stripped.split(':', 1)[1].strip())
                    i += 1
                elif stripped.startswith('compose_file:'):
                    config['compose_file'] = self._parse_value(stripped.split(':', 1)[1].strip())
                    i += 1
                elif stripped.startswith('main_service:'):
                    config['main_service'] = self._parse_value(stripped.split(':', 1)[1].strip())
                    i += 1
                elif stripped.startswith('when '):
                    # Parse conditional runtime config
                    condition = stripped[5:].rstrip(':').strip()
                    cond_config, i = self._parse_block_dict(lines, i + 1, indent + 4)
                    conditions.append((condition, cond_config))
                elif stripped == 'default:':
                    default_config, i = self._parse_block_dict(lines, i + 1, indent + 4)
                else:
                    i += 1
            else:
                i += 1

        if default_config:
            config.update(default_config)

        return RuntimeDef(
            type=runtime_type,
            config=config,
            conditions=conditions,
            default_config=default_config
        ), i

    def _parse_dataset(self, lines: List[str], start: int) -> tuple:
        """Parse dataset section."""
        source = None
        filter_expr = None
        transform = None

        base_indent = self._get_indent(lines[start])
        i = start

        while i < len(lines):
            line = lines[i]
            indent = self._get_indent(line)

            if indent < base_indent:
                break

            if indent == base_indent:
                stripped = line.strip()

                if stripped.startswith('from:'):
                    source = stripped.split(':', 1)[1].strip()
                    i += 1
                elif stripped.startswith('filter:'):
                    filter_expr = stripped.split(':', 1)[1].strip()
                    i += 1
                elif stripped.startswith('transform:'):
                    # Check if it's a multi-line dict
                    if i + 1 < len(lines) and self._get_indent(lines[i + 1]) > indent:
                        transform_dict, i = self._parse_block_dict(lines, i + 1, indent + 4)
                        transform = str(transform_dict)
                    else:
                        transform = stripped.split(':', 1)[1].strip()
                        i += 1
                else:
                    i += 1
            else:
                i += 1

        return DatasetDef(source=source, filter_expr=filter_expr, transform=transform), i

    def _parse_reset(self, lines: List[str], start: int) -> tuple:
        """Parse reset section."""
        prompt_template = ""

        base_indent = self._get_indent(lines[start])
        i = start

        while i < len(lines):
            line = lines[i]
            indent = self._get_indent(line)

            if indent < base_indent:
                break

            stripped = line.strip()

            if stripped.startswith('prompt:'):
                # Check for multiline string (|)
                rest = stripped.split(':', 1)[1].strip()
                if rest == '|':
                    # Multiline string
                    i += 1
                    prompt_lines = []
                    while i < len(lines):
                        line = lines[i]
                        if self._get_indent(line) <= base_indent and line.strip():
                            break
                        prompt_lines.append(line.rstrip())
                        i += 1
                    # Remove common indent
                    if prompt_lines:
                        min_indent = min(self._get_indent(l) for l in prompt_lines if l.strip())
                        prompt_template = '\n'.join(l[min_indent:] for l in prompt_lines)
                else:
                    prompt_template = rest
                    i += 1
                break
            else:
                i += 1

        return ResetDef(prompt_template=prompt_template), i

    def _parse_step(self, lines: List[str], start: int) -> tuple:
        """Parse step section."""
        handlers = []
        default_handler = None

        base_indent = self._get_indent(lines[start])
        i = start

        while i < len(lines):
            line = lines[i]
            indent = self._get_indent(line)

            if indent < base_indent:
                break

            if indent == base_indent:
                stripped = line.strip()

                if stripped.startswith('on '):
                    pattern = stripped[3:].rstrip(':').strip()
                    statements, i = self._parse_handler_body(lines, i + 1, indent + 4)
                    handlers.append(ActionHandler(pattern=pattern, statements=statements))
                elif stripped == 'default:':
                    statements, i = self._parse_handler_body(lines, i + 1, indent + 4)
                    default_handler = ActionHandler(pattern=None, statements=statements)
                else:
                    i += 1
            else:
                i += 1

        return StepDef(handlers=handlers, default_handler=default_handler), i

    def _parse_handler_body(self, lines: List[str], start: int, target_indent: int) -> tuple:
        """Parse handler body statements."""
        statements = []
        i = start

        while i < len(lines):
            line = lines[i]
            indent = self._get_indent(line)

            if indent < target_indent:
                break

            if indent == target_indent:
                stripped = line.strip()
                if stripped:
                    statements.append(stripped)
            i += 1

        return statements, i

    def _parse_score(self, lines: List[str], start: int) -> tuple:
        """Parse score section."""
        expression = ""

        base_indent = self._get_indent(lines[start])
        i = start

        if i < len(lines):
            line = lines[i]
            indent = self._get_indent(line)
            if indent >= base_indent:
                expression = line.strip()
                i += 1

        return ScoreDef(expression=expression), i

    def _parse_block_dict(self, lines: List[str], start: int, target_indent: int) -> tuple:
        """Parse a block as a dictionary."""
        result = {}
        i = start

        while i < len(lines):
            line = lines[i]
            indent = self._get_indent(line)

            if indent < target_indent:
                break

            if indent == target_indent:
                stripped = line.strip()
                if ':' in stripped:
                    key, value = stripped.split(':', 1)
                    result[key.strip()] = self._parse_value(value.strip())
            i += 1

        return result, i

    def _parse_value(self, value: str) -> Any:
        """Parse a value, removing quotes if present."""
        value = value.strip()
        if (value.startswith('"') and value.endswith('"')) or \
           (value.startswith("'") and value.endswith("'")):
            return value[1:-1]
        return value

    def _strip_comments(self, line: str) -> str:
        """Strip comments from line."""
        if '#' in line:
            # Simple comment stripping (doesn't handle # in strings)
            line = line.split('#')[0]
        return line

    def _get_indent(self, line: str) -> int:
        """Get indentation level of line."""
        return len(line) - len(line.lstrip())

    def _default_runtime(self) -> RuntimeDef:
        """Default runtime configuration."""
        return RuntimeDef(
            type="docker",
            config={"image": "python:3.11"},
            conditions=[],
            default_config={}
        )

    def _default_dataset(self) -> DatasetDef:
        """Default dataset configuration."""
        return DatasetDef(source='jsonl("tasks.jsonl")')

    def _default_reset(self) -> ResetDef:
        """Default reset configuration."""
        return ResetDef(prompt_template="{{ task.prompt }}")

    def _default_step(self) -> StepDef:
        """Default step configuration."""
        return StepDef(
            handlers=[],
            default_handler=ActionHandler(
                pattern=None,
                statements=['observation: "Action received"', 'done: false']
            )
        )


class DSLInterpreter:
    """Interpret DSL AST into working environment."""

    def __init__(self):
        self.builtins = DSL_BUILTINS.copy()

    def interpret(self, ast: EnvDef) -> "Env":
        """Create environment from AST."""
        from .env import Env

        # Create dataset loader
        dataset_loader = self._create_dataset_loader(ast.dataset)

        # Create reset function
        reset_fn = self._create_reset_function(ast.reset)

        # Create step function
        step_fn = self._create_step_function(ast.step)

        # Create score function
        score_fn = None
        if ast.score:
            score_fn = self._create_score_function(ast.score)

        # Create runtime selector
        runtime_selector = self._create_runtime_selector(ast.runtime)

        return Env(
            name=ast.name,
            max_turns=ast.max_turns,
            dataset_loader=dataset_loader,
            reset_fn=reset_fn,
            step_fn=step_fn,
            score_fn=score_fn,
            runtime_config=ast.runtime,
            runtime_selector=runtime_selector
        )

    def _create_dataset_loader(self, dataset_def: DatasetDef):
        """Create dataset loader function."""
        def loader():
            # Execute the source expression
            data = self._eval_expression(dataset_def.source, {})

            # Apply filter if present
            if dataset_def.filter_expr:
                filtered = []
                for item in data:
                    ctx = {'task': item, 'item': item}
                    if self._eval_expression(dataset_def.filter_expr, ctx):
                        filtered.append(item)
                data = filtered

            # Apply transform if present
            if dataset_def.transform:
                transformed = []
                for item in data:
                    ctx = {'item': item}
                    result = self._eval_expression(dataset_def.transform, ctx)
                    if isinstance(result, dict):
                        # Convert dict to Task
                        task = Task(
                            id=result.get('id', str(len(transformed))),
                            prompt=result.get('prompt', ''),
                            metadata=result.get('metadata', {}),
                            expected_output=result.get('expected_output')
                        )
                        transformed.append(task)
                    else:
                        transformed.append(result)
                data = transformed

            # Convert to Task objects if not already
            tasks = []
            for item in data:
                if isinstance(item, Task):
                    tasks.append(item)
                elif isinstance(item, dict):
                    tasks.append(Task(
                        id=item.get('id', str(len(tasks))),
                        prompt=item.get('prompt', ''),
                        metadata=item.get('metadata', {}),
                        expected_output=item.get('expected_output')
                    ))
                else:
                    tasks.append(Task(id=str(len(tasks)), prompt=str(item)))

            return tasks

        return loader

    def _create_reset_function(self, reset_def: ResetDef):
        """Create reset function."""
        def reset_fn(task: Task, runtime_info) -> str:
            # Render prompt template
            template = Template(reset_def.prompt_template)
            context = {
                'task': {
                    'prompt': task.prompt,
                    'id': task.id,
                    'metadata': task.metadata,
                    'expected_output': task.expected_output
                },
                'runtime': {
                    'main_url': runtime_info.main_url,
                    'type': runtime_info.type.value if hasattr(runtime_info.type, 'value') else runtime_info.type
                }
            }
            return template.render(**context)

        return reset_fn

    def _create_step_function(self, step_def: StepDef):
        """Create step function."""
        def step_fn(action: str, state: EnvState) -> StepResult:
            # Try each handler
            for handler in step_def.handlers:
                # Check if pattern matches
                matched = self._check_pattern(handler.pattern, action, state)
                if matched is not None:
                    return self._execute_handler(handler, action, state, matched)

            # Use default handler
            if step_def.default_handler:
                return self._execute_handler(step_def.default_handler, action, state, None)

            # Fallback
            return StepResult(observation="Unknown action", reward=0.0, done=False)

        return step_fn

    def _create_score_function(self, score_def: ScoreDef):
        """Create score function."""
        def score_fn(trajectory):
            ctx = {'trajectory': trajectory}
            return self._eval_expression(score_def.expression, ctx)

        return score_fn

    def _create_runtime_selector(self, runtime_def: RuntimeDef):
        """Create runtime selector function."""
        def selector(task: Task) -> Dict[str, Any]:
            # Check conditions
            for condition, config in runtime_def.conditions:
                ctx = {'task': task}
                if self._eval_expression(condition, ctx):
                    return config

            # Return default config
            return runtime_def.config

        return selector

    def _check_pattern(self, pattern: str, action: str, state: EnvState) -> Any:
        """Check if pattern matches action."""
        # Pattern is a function call expression
        ctx = self._build_context(action, state)
        try:
            result = self._eval_expression(pattern, ctx)
            if result:
                return result
        except Exception:
            pass
        return None

    def _execute_handler(self, handler: ActionHandler, action: str, state: EnvState, matched: Any) -> StepResult:
        """Execute handler statements."""
        ctx = self._build_context(action, state)
        ctx['matched'] = matched

        observation = ""
        reward = 0.0
        done = False
        info = {}

        for statement in handler.statements:
            # Parse statement
            if ':' in statement:
                key, value_expr = statement.split(':', 1)
                key = key.strip()
                value_expr = value_expr.strip()

                # Evaluate value
                value = self._eval_expression(value_expr, ctx)

                # Store in context for next statements
                ctx[key] = value

                # Map to result fields
                if key == 'observation':
                    observation = str(value)
                elif key == 'reward':
                    reward = float(value)
                elif key == 'done':
                    done = bool(value)
                elif key == 'response':
                    ctx['response'] = value
                else:
                    info[key] = value

        return StepResult(observation=observation, reward=reward, done=done, info=info)

    def _build_context(self, action: str, state: EnvState) -> Dict[str, Any]:
        """Build execution context."""
        return {
            'action': action,
            'state': state,
            'task': state.task,
            'runtime': state.runtime,
            'trajectory': state.trajectory,
            **self.builtins
        }

    def _eval_expression(self, expr: str, ctx: Dict[str, Any]) -> Any:
        """Evaluate DSL expression."""
        try:
            # Handle dict literals
            if expr.startswith('{') and expr.endswith('}'):
                # Parse as dict
                return eval(expr, {"__builtins__": {}}, ctx)

            # Handle string literals
            if (expr.startswith('"') and expr.endswith('"')) or \
               (expr.startswith("'") and expr.endswith("'")):
                return expr[1:-1]

            # Evaluate expression
            return eval(expr, {"__builtins__": {}}, ctx)
        except Exception as e:
            # If evaluation fails, return as string
            return expr
