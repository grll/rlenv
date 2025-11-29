"""CLI for running DSL-defined environments."""

import click
from pathlib import Path

from .dsl import DSLParser, DSLInterpreter
from .server import serve_env


@click.group()
def cli():
    """DSL-based RL Environment Framework CLI."""
    pass


@cli.command()
@click.argument('dsl_file', type=click.Path(exists=True))
@click.option('--serve', is_flag=True, help='Serve environment via HTTP API')
@click.option('--host', default='0.0.0.0', help='Server host')
@click.option('--port', default=8080, type=int, help='Server port')
@click.option('--task-id', help='Specific task ID to run')
def run(dsl_file: str, serve: bool, host: str, port: int, task_id: str):
    """Run or serve a DSL-defined environment.

    Examples:

        # Interactive mode
        $ rlenv-dsl run examples/code_env.dsl

        # Serve via HTTP API
        $ rlenv-dsl run examples/code_env.dsl --serve

        # Custom host/port
        $ rlenv-dsl run examples/code_env.dsl --serve --host localhost --port 9000

        # Run specific task
        $ rlenv-dsl run examples/code_env.dsl --task-id task-123
    """
    # Load and parse DSL
    dsl_path = Path(dsl_file)
    with open(dsl_path) as f:
        dsl_text = f.read()

    parser = DSLParser()
    ast = parser.parse(dsl_text)

    interpreter = DSLInterpreter()
    env = interpreter.interpret(ast)

    # Load tasks
    env.load_tasks()

    if serve:
        # Serve via HTTP API
        serve_env(env, host=host, port=port)
    else:
        # Interactive mode
        try:
            if task_id:
                env.reset(task_id=task_id)
            env.run_interactive()
        finally:
            env.cleanup()


@cli.command()
@click.argument('dsl_file', type=click.Path(exists=True))
def validate(dsl_file: str):
    """Validate a DSL file.

    Examples:

        $ rlenv-dsl validate examples/code_env.dsl
    """
    dsl_path = Path(dsl_file)

    try:
        with open(dsl_path) as f:
            dsl_text = f.read()

        parser = DSLParser()
        ast = parser.parse(dsl_text)

        click.echo(click.style('✓ DSL is valid', fg='green'))
        click.echo(f'\nEnvironment: {ast.name}')
        click.echo(f'Max turns: {ast.max_turns}')
        click.echo(f'Runtime type: {ast.runtime.type}')
        click.echo(f'Dataset source: {ast.dataset.source}')
        click.echo(f'Step handlers: {len(ast.step.handlers)}')
        if ast.score:
            click.echo(f'Score function: {ast.score.expression}')

    except Exception as e:
        click.echo(click.style(f'✗ Validation failed: {e}', fg='red'))
        raise click.Abort()


@cli.command()
@click.argument('dsl_file', type=click.Path(exists=True))
def info(dsl_file: str):
    """Show information about a DSL environment.

    Examples:

        $ rlenv-dsl info examples/code_env.dsl
    """
    dsl_path = Path(dsl_file)

    with open(dsl_path) as f:
        dsl_text = f.read()

    parser = DSLParser()
    ast = parser.parse(dsl_text)

    interpreter = DSLInterpreter()
    env = interpreter.interpret(ast)

    # Load tasks
    env.load_tasks()

    click.echo(f'\n=== Environment: {env.name} ===\n')
    click.echo(f'Max turns: {env.max_turns}')
    click.echo(f'Number of tasks: {len(env.tasks)}')
    click.echo(f'\nRuntime:')
    click.echo(f'  Type: {ast.runtime.type}')
    click.echo(f'  Config: {ast.runtime.config}')
    if ast.runtime.conditions:
        click.echo(f'  Conditions: {len(ast.runtime.conditions)}')

    click.echo(f'\nDataset:')
    click.echo(f'  Source: {ast.dataset.source}')
    if ast.dataset.filter_expr:
        click.echo(f'  Filter: {ast.dataset.filter_expr}')
    if ast.dataset.transform:
        click.echo(f'  Transform: {ast.dataset.transform}')

    click.echo(f'\nStep Handlers:')
    for i, handler in enumerate(ast.step.handlers):
        click.echo(f'  {i+1}. Pattern: {handler.pattern}')
    if ast.step.default_handler:
        click.echo(f'  Default handler: Yes')

    if ast.score:
        click.echo(f'\nScore: {ast.score.expression}')

    click.echo()


@cli.command()
def grammar():
    """Show the DSL grammar specification.

    Examples:

        $ rlenv-dsl grammar
    """
    from .grammar import print_grammar
    print_grammar()


@cli.command()
@click.argument('name')
@click.option('--output', '-o', help='Output file path')
def create(name: str, output: str):
    """Create a new DSL environment template.

    Examples:

        $ rlenv-dsl create my_env -o my_env.dsl
    """
    template = f'''env {name}:
    max_turns: 10

    runtime:
        type: docker
        image: "python:3.11"

    dataset:
        from: jsonl("tasks.jsonl")

    reset:
        prompt: |
            You are solving a task.

            Task: {{{{ task.prompt }}}}

            Please provide your solution.

    step:
        on extract_code(action, "python"):
            response = http_post(runtime.main_url + "/execute", {{"code": matched}})
            observation: response.json().output
            reward: 1.0 if response.json().success else 0.0
            done: response.json().success

        default:
            observation: "Please provide code in a code block."
            reward: 0.0
            done: false

    score:
        trajectory.total_reward / len(trajectory.steps)
'''

    if output:
        output_path = Path(output)
        with open(output_path, 'w') as f:
            f.write(template)
        click.echo(f'Created {output_path}')
    else:
        click.echo(template)


def main():
    """Main entry point."""
    cli()


if __name__ == '__main__':
    main()
