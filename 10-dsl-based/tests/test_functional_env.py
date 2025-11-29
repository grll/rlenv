"""Tests for functional RL environment framework.

These tests demonstrate the complete functionality of the framework.
"""

import pytest
from rlenv_functional import (
    # Environment
    create_env,
    create_static_dataset,
    create_simple_reset,
    # Types
    Task,
    Observation,
    StepResult,
    EnvState,
    LocalRuntimeConfig,
    # Runtime
    create_runtime,
    execute_command,
    write_file,
    read_file,
    # Runner
    run_episode,
    create_scripted_policy,
    create_random_policy,
    evaluate_policy,
    # Combinators
    compose,
    pipe,
    with_retry,
)


# ==============================================================================
# Test Basic Types
# ==============================================================================

def test_task_immutability():
    """Test that Task is immutable."""
    task = Task(id="1", prompt="test")
    with pytest.raises(AttributeError):
        task.id = "2"  # type: ignore


def test_env_state_next_turn():
    """Test EnvState.next_turn creates new state."""
    state1 = EnvState()
    state2 = state1.next_turn("action1")

    assert state1.turn == 0
    assert state2.turn == 1
    assert state2.history == ("action1",)
    assert state1.history == ()  # Original unchanged


def test_env_state_with_data():
    """Test EnvState.with_data creates new state."""
    state1 = EnvState()
    state2 = state1.with_data(key="value")

    assert state1.data == {}
    assert state2.data == {"key": "value"}


# ==============================================================================
# Test Runtime
# ==============================================================================

def test_local_runtime_creation():
    """Test creating local runtime."""
    import tempfile
    import os

    with tempfile.TemporaryDirectory() as tmpdir:
        config = LocalRuntimeConfig(working_dir=tmpdir)
        ctx, cleanup = create_runtime(config)

        try:
            assert ctx.config == config
            assert ctx.working_dir == tmpdir
            assert os.path.exists(tmpdir)
        finally:
            cleanup()


def test_local_runtime_execute():
    """Test executing command in local runtime."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        config = LocalRuntimeConfig(working_dir=tmpdir)
        ctx, cleanup = create_runtime(config)

        try:
            result = execute_command(ctx, "echo 'hello world'")
            assert result.success
            assert "hello world" in result.stdout
        finally:
            cleanup()


def test_local_runtime_write_read():
    """Test writing and reading files in local runtime."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        config = LocalRuntimeConfig(working_dir=tmpdir)
        ctx, cleanup = create_runtime(config)

        try:
            # Write file
            content = "test content\n"
            success = write_file(ctx, "test.txt", content)
            assert success

            # Read file
            read_content = read_file(ctx, "test.txt")
            assert read_content == content
        finally:
            cleanup()


# ==============================================================================
# Test Environment Creation
# ==============================================================================

def test_create_static_dataset():
    """Test creating dataset from static list."""
    tasks = [
        Task(id="1", prompt="task 1"),
        Task(id="2", prompt="task 2"),
    ]
    dataset_fn = create_static_dataset(tasks)

    result = list(dataset_fn())
    assert len(result) == 2
    assert result[0].id == "1"
    assert result[1].id == "2"


def test_create_simple_reset():
    """Test creating simple reset function."""
    reset_fn = create_simple_reset("Question: {prompt}")

    task = Task(id="1", prompt="What is 2+2?")
    # Create minimal runtime context
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        config = LocalRuntimeConfig(working_dir=tmpdir)
        ctx, cleanup = create_runtime(config)
        try:
            obs = reset_fn(task, ctx)
            assert obs.content == "Question: What is 2+2?"
        finally:
            cleanup()


def test_create_env():
    """Test creating environment from functions."""
    import tempfile

    def runtime_fn(task):
        return LocalRuntimeConfig(working_dir=tempfile.mkdtemp())

    def dataset_fn():
        yield Task(id="1", prompt="test")

    def reset_fn(task, ctx):
        return Observation(content=task.prompt)

    def step_fn(action, ctx, state):
        done = action == "done"
        new_state = state.next_turn()
        return StepResult(Observation("ok"), reward=1.0, done=done), new_state

    env = create_env(
        name="test_env",
        runtime_fn=runtime_fn,
        dataset_fn=dataset_fn,
        reset_fn=reset_fn,
        step_fn=step_fn,
        max_turns=5
    )

    assert env.name == "test_env"
    assert env.max_turns == 5
    assert callable(env.reset_fn)
    assert callable(env.step_fn)


# ==============================================================================
# Test Episode Running
# ==============================================================================

def test_run_episode_simple():
    """Test running a simple episode."""
    import tempfile

    # Create simple environment
    def runtime_fn(task):
        return LocalRuntimeConfig(working_dir=tempfile.mkdtemp())

    def dataset_fn():
        yield Task(id="1", prompt="test", expected_output="done")

    def reset_fn(task, ctx):
        return Observation(content=f"Prompt: {task.prompt}")

    def step_fn(action, ctx, state):
        done = action == "done"
        new_state = state.next_turn()
        reward = 1.0 if done else 0.0
        return StepResult(Observation(f"Action: {action}"), reward=reward, done=done), new_state

    env = create_env(
        name="simple",
        runtime_fn=runtime_fn,
        dataset_fn=dataset_fn,
        reset_fn=reset_fn,
        step_fn=step_fn,
        max_turns=3
    )

    # Create policy
    policy = create_scripted_policy(["action1", "action2", "done"])

    # Run episode
    task = next(env.dataset_fn())
    trajectory = run_episode(env, task, policy)

    assert trajectory.length == 3
    assert trajectory.steps[0].action == "action1"
    assert trajectory.steps[1].action == "action2"
    assert trajectory.steps[2].action == "done"
    assert trajectory.total_reward == 1.0


def test_scripted_policy():
    """Test scripted policy."""
    script = ["action1", "action2", "action3"]
    policy = create_scripted_policy(script)

    obs = Observation("test")
    state = EnvState()

    assert policy(obs, state) == "action1"
    assert policy(obs, state.next_turn()) == "action2"
    assert policy(obs, state.next_turn().next_turn()) == "action3"


def test_random_policy():
    """Test random policy."""
    actions = ["a", "b", "c"]
    policy = create_random_policy(actions)

    obs = Observation("test")
    state = EnvState()

    # Run multiple times to ensure randomness
    results = [policy(obs, state) for _ in range(10)]
    assert all(r in actions for r in results)


# ==============================================================================
# Test Combinators
# ==============================================================================

def test_compose():
    """Test function composition."""
    add_one = lambda x: x + 1
    double = lambda x: x * 2

    f = compose(add_one, double)
    result = f(5)  # (5 * 2) + 1 = 11
    assert result == 11


def test_pipe():
    """Test pipe function."""
    add_one = lambda x: x + 1
    double = lambda x: x * 2

    result = pipe(5, double, add_one)  # (5 * 2) + 1 = 11
    assert result == 11


def test_with_retry():
    """Test retry combinator."""
    call_count = [0]

    def flaky_function():
        call_count[0] += 1
        if call_count[0] < 3:
            raise ValueError("Not yet")
        return "success"

    wrapped = with_retry(flaky_function, max_retries=5)
    result = wrapped()

    assert result == "success"
    assert call_count[0] == 3


# ==============================================================================
# Test Complete Workflow
# ==============================================================================

def test_complete_workflow():
    """Test complete workflow: environment + episode + evaluation."""
    import tempfile

    # Build environment
    tasks = [
        Task(id="1", prompt="count to 3", expected_output="3"),
        Task(id="2", prompt="count to 5", expected_output="5"),
    ]

    def runtime_fn(task):
        return LocalRuntimeConfig(working_dir=tempfile.mkdtemp())

    dataset_fn = create_static_dataset(tasks)

    def reset_fn(task, ctx):
        return Observation(content=f"Task: {task.prompt}")

    def step_fn(action, ctx, state):
        # Extract target from task
        target = state.data.get("target", "3")
        done = action.strip() == target
        new_state = state.next_turn()
        reward = 1.0 if done else 0.0
        return StepResult(Observation("ok"), reward=reward, done=done), new_state

    env = create_env(
        name="counter",
        runtime_fn=runtime_fn,
        dataset_fn=dataset_fn,
        reset_fn=reset_fn,
        step_fn=step_fn,
        max_turns=5
    )

    # Create policy that tries different numbers
    policy = create_random_policy(["1", "2", "3", "4", "5"])

    # Evaluate
    metrics = evaluate_policy(env, policy, num_episodes=4)

    assert metrics["num_episodes"] == 4
    assert "mean_score" in metrics
    assert "mean_reward" in metrics
    assert "mean_length" in metrics


# ==============================================================================
# Integration Test
# ==============================================================================

def test_calculator_environment():
    """Integration test: Calculator environment."""
    import tempfile

    def runtime_fn(task):
        return LocalRuntimeConfig(working_dir=tempfile.mkdtemp())

    def dataset_fn():
        problems = [
            ("2 + 3", "5"),
            ("10 - 4", "6"),
            ("3 * 4", "12"),
        ]
        for i, (expr, answer) in enumerate(problems):
            yield Task(id=str(i), prompt=expr, expected_output=answer)

    def reset_fn(task, ctx):
        return Observation(content=f"Calculate: {task.prompt} = ?")

    def step_fn(action, ctx, state):
        # Get expected answer
        expected = state.data.get("expected", "")

        # Evaluate user's answer
        answer = action.strip()
        correct = answer == expected

        new_state = state.next_turn()
        reward = 1.0 if correct else -0.1

        if correct:
            return StepResult(Observation("Correct!"), reward=reward, done=True), new_state
        else:
            return StepResult(Observation("Wrong, try again"), reward=reward, done=False), new_state

    env = create_env(
        name="calculator",
        runtime_fn=runtime_fn,
        dataset_fn=dataset_fn,
        reset_fn=reset_fn,
        step_fn=step_fn,
        max_turns=3
    )

    # Test with correct answers
    policy = create_scripted_policy(["5", "6", "12"])

    # Run through dataset
    dataset = env.dataset_fn()
    total_reward = 0

    for task in dataset:
        # Need to inject expected answer into state somehow
        # For this test, we'll manually create the runtime and state
        runtime_config = env.runtime_fn(task)
        ctx, cleanup = create_runtime(runtime_config)

        try:
            state = EnvState().with_data(expected=task.expected_output)
            obs = env.reset_fn(task, ctx)

            # Take one step with correct answer
            action = task.expected_output
            result, state = env.step_fn(action, ctx, state)

            assert result.done
            assert result.reward == 1.0
            total_reward += result.reward
        finally:
            cleanup()

    assert total_reward == 3.0  # All correct


if __name__ == "__main__":
    """
    Run tests with: pytest tests/test_functional_env.py -v
    """
    pytest.main([__file__, "-v"])
