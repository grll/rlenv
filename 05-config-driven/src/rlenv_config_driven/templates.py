"""Jinja2 templating utilities for config-driven environments."""

from jinja2 import Environment, BaseLoader, TemplateSyntaxError, UndefinedError
from typing import Any
import json


class StringLoader(BaseLoader):
    """Load templates from strings."""

    def get_source(self, environment: Environment, template: str) -> tuple[str, None, None]:
        """Get template source."""
        return template, None, None


class TemplateEngine:
    """Template engine for rendering prompts and responses."""

    def __init__(self, enable_debug: bool = False):
        """Initialize template engine.

        Args:
            enable_debug: Whether to enable debug mode for templates
        """
        self.env = Environment(
            loader=StringLoader(),
            autoescape=False,  # We're generating prompts, not HTML
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=True,
        )

        # Add custom filters
        self.env.filters['tojson'] = json.dumps
        self.env.filters['fromjson'] = json.loads
        self.env.filters['default'] = lambda value, default='': value if value is not None else default

        self.enable_debug = enable_debug

    def render(self, template: str, context: dict[str, Any]) -> str:
        """Render a template with the given context.

        Args:
            template: Template string
            context: Context variables

        Returns:
            Rendered template

        Raises:
            TemplateSyntaxError: If template syntax is invalid
            UndefinedError: If required variable is missing
        """
        try:
            tmpl = self.env.from_string(template)
            return tmpl.render(**context)
        except TemplateSyntaxError as e:
            raise ValueError(f"Template syntax error: {e}")
        except UndefinedError as e:
            if self.enable_debug:
                print(f"Warning: Undefined variable in template: {e}")
                return template  # Return original if in debug mode
            raise ValueError(f"Undefined variable in template: {e}")
        except Exception as e:
            raise ValueError(f"Template rendering error: {e}")

    def render_if_template(self, value: str | dict | Any, context: dict[str, Any]) -> Any:
        """Render value if it's a template string, otherwise return as-is.

        Args:
            value: Value to render (string, dict, or other)
            context: Context variables

        Returns:
            Rendered value
        """
        if isinstance(value, str):
            # Check if it looks like a template (contains {{ or {%)
            if '{{' in value or '{%' in value:
                return self.render(value, context)
            return value
        elif isinstance(value, dict):
            # Recursively render dict values
            return {k: self.render_if_template(v, context) for k, v in value.items()}
        elif isinstance(value, list):
            # Recursively render list items
            return [self.render_if_template(item, context) for item in value]
        else:
            return value

    def evaluate_expression(self, expression: str, context: dict[str, Any]) -> Any:
        """Evaluate a Python expression with the given context.

        This is used for conditions like "response.success == true" or
        "task.metadata['needs_db']".

        Args:
            expression: Python expression to evaluate
            context: Context variables

        Returns:
            Evaluation result

        Raises:
            ValueError: If expression is invalid
        """
        try:
            # Create a safe evaluation environment
            # Only allow context variables and basic operations
            safe_dict = {
                '__builtins__': {
                    'True': True,
                    'False': False,
                    'None': None,
                    'len': len,
                    'sum': sum,
                    'min': min,
                    'max': max,
                    'abs': abs,
                    'round': round,
                    'int': int,
                    'float': float,
                    'str': str,
                    'bool': bool,
                },
                **context
            }
            return eval(expression, safe_dict)
        except Exception as e:
            raise ValueError(f"Expression evaluation error: {e}")

    def select_by_rules(
        self,
        rules: list[dict[str, Any]],
        context: dict[str, Any],
        value_key: str = 'value'
    ) -> Any:
        """Select a value based on conditional rules.

        Rules are evaluated in order. The first rule whose 'when' condition
        evaluates to True is selected. If no rule matches and there's a
        rule without 'when', that's the default.

        Args:
            rules: List of rules with 'when' conditions and values
            context: Context for evaluating conditions
            value_key: Key to extract from matching rule

        Returns:
            Value from the first matching rule

        Raises:
            ValueError: If no rule matches
        """
        default_rule = None

        for rule in rules:
            if 'when' not in rule or rule['when'] is None:
                default_rule = rule
                continue

            condition = rule['when']
            try:
                if self.evaluate_expression(condition, context):
                    return rule.get(value_key)
            except Exception as e:
                if self.enable_debug:
                    print(f"Warning: Rule condition failed: {condition} - {e}")
                continue

        if default_rule:
            return default_rule.get(value_key)

        raise ValueError("No matching rule found and no default rule provided")

    def compute_reward(
        self,
        reward_rules: list[dict[str, Any]],
        context: dict[str, Any]
    ) -> float:
        """Compute reward based on reward rules.

        Args:
            reward_rules: List of reward rules
            context: Context for evaluating conditions

        Returns:
            Computed reward
        """
        if not reward_rules:
            return 0.0

        result = self.select_by_rules(reward_rules, context, value_key='reward')

        # If result is a string (expression), evaluate it
        if isinstance(result, str):
            result = self.evaluate_expression(result, context)

        return float(result)


def create_template_engine(enable_debug: bool = False) -> TemplateEngine:
    """Create a new template engine instance.

    Args:
        enable_debug: Whether to enable debug mode

    Returns:
        TemplateEngine instance
    """
    return TemplateEngine(enable_debug=enable_debug)
