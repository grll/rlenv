"""Built-in step plugins for executing actions."""

import logging
import json
import requests
from typing import Optional, Callable
from ..plugin import StepPlugin, PluginRegistry
from ..types import RuntimeContext, StepResult, Observation

logger = logging.getLogger(__name__)


@PluginRegistry.register("bash_step")
class BashStepPlugin(StepPlugin):
    """Plugin for executing bash commands in the runtime.

    Example:
        env.use(BashStepPlugin())
    """

    def __init__(
        self,
        reward_fn: Optional[Callable[[str, str, int], float]] = None,
        done_fn: Optional[Callable[[str, str, int], bool]] = None
    ):
        """Initialize bash step plugin.

        Args:
            reward_fn: Function to compute reward from (stdout, stderr, return_code)
            done_fn: Function to determine if episode is done from (stdout, stderr, return_code)
        """
        self.reward_fn = reward_fn or self._default_reward
        self.done_fn = done_fn or self._default_done

    def setup(self, env) -> None:
        """Setup plugin."""
        logger.info("Configured bash step execution")

    def _default_reward(self, stdout: str, stderr: str, return_code: int) -> float:
        """Default reward: 1.0 if success, 0.0 if error."""
        return 1.0 if return_code == 0 else 0.0

    def _default_done(self, stdout: str, stderr: str, return_code: int) -> bool:
        """Default done: episode not done after single step."""
        return False

    def step(self, action: str, runtime: RuntimeContext) -> StepResult:
        """Execute a bash command.

        Args:
            action: Bash command to execute
            runtime: Runtime context

        Returns:
            StepResult
        """
        try:
            stdout, stderr, return_code = runtime.execute(action)

            # Compute reward and done
            reward = self.reward_fn(stdout, stderr, return_code)
            done = self.done_fn(stdout, stderr, return_code)

            # Create observation
            observation = Observation(
                text=stdout if stdout else stderr,
                metadata={
                    "stdout": stdout,
                    "stderr": stderr,
                    "return_code": return_code
                }
            )

            return StepResult(
                observation=observation,
                reward=reward,
                done=done,
                info={
                    "return_code": return_code,
                    "command": action
                }
            )

        except Exception as e:
            logger.error(f"Error executing bash command: {e}")
            return StepResult(
                observation=Observation(
                    text=f"Error: {str(e)}",
                    error=str(e),
                    metadata={"error": str(e)}
                ),
                reward=0.0,
                done=True,
                info={"error": str(e)}
            )


@PluginRegistry.register("http_step")
class HTTPStepPlugin(StepPlugin):
    """Plugin for making HTTP requests to the runtime.

    Example:
        env.use(HTTPStepPlugin(base_url="http://localhost:8080", endpoint="/execute"))
    """

    def __init__(
        self,
        endpoint: str = "/execute",
        base_url: Optional[str] = None,
        method: str = "POST",
        timeout: float = 30.0,
        reward_field: str = "reward",
        done_field: str = "done"
    ):
        """Initialize HTTP step plugin.

        Args:
            endpoint: API endpoint to call
            base_url: Base URL (if None, uses runtime metadata)
            method: HTTP method (GET, POST, etc.)
            timeout: Request timeout in seconds
            reward_field: Field name for reward in response
            done_field: Field name for done in response
        """
        self.endpoint = endpoint
        self.base_url = base_url
        self.method = method.upper()
        self.timeout = timeout
        self.reward_field = reward_field
        self.done_field = done_field

    def setup(self, env) -> None:
        """Setup plugin."""
        logger.info(f"Configured HTTP step execution: {self.method} {self.endpoint}")

    def step(self, action: str, runtime: RuntimeContext) -> StepResult:
        """Make an HTTP request.

        Args:
            action: Action data (will be sent as JSON)
            runtime: Runtime context

        Returns:
            StepResult
        """
        try:
            # Determine base URL
            url = self.base_url
            if not url:
                # Try to get from runtime metadata
                if "base_url" in runtime.metadata:
                    url = runtime.metadata["base_url"]
                elif "ports" in runtime.metadata:
                    port = list(runtime.metadata["ports"].values())[0]
                    url = f"http://localhost:{port}"
                else:
                    url = "http://localhost:8080"

            full_url = f"{url}{self.endpoint}"

            # Prepare request
            if self.method == "POST":
                response = requests.post(
                    full_url,
                    json={"action": action},
                    timeout=self.timeout
                )
            elif self.method == "GET":
                response = requests.get(
                    full_url,
                    params={"action": action},
                    timeout=self.timeout
                )
            else:
                raise ValueError(f"Unsupported HTTP method: {self.method}")

            # Parse response
            response.raise_for_status()
            data = response.json()

            observation = Observation(
                text=data.get("observation", data.get("output", str(data))),
                metadata={"response": data}
            )

            reward = float(data.get(self.reward_field, 0.0))
            done = bool(data.get(self.done_field, False))

            return StepResult(
                observation=observation,
                reward=reward,
                done=done,
                info={"url": full_url, "status_code": response.status_code}
            )

        except requests.Timeout:
            logger.error(f"HTTP request timed out after {self.timeout}s")
            return StepResult(
                observation=Observation(
                    text="Request timed out",
                    error="timeout",
                    metadata={"error": "timeout"}
                ),
                reward=0.0,
                done=True,
                info={"error": "timeout"}
            )

        except Exception as e:
            logger.error(f"Error making HTTP request: {e}")
            return StepResult(
                observation=Observation(
                    text=f"Error: {str(e)}",
                    error=str(e),
                    metadata={"error": str(e)}
                ),
                reward=0.0,
                done=True,
                info={"error": str(e)}
            )


@PluginRegistry.register("python_step")
class PythonStepPlugin(StepPlugin):
    """Plugin for executing Python code in the runtime.

    Example:
        env.use(PythonStepPlugin())
    """

    def __init__(
        self,
        reward_fn: Optional[Callable[[str, str, int], float]] = None,
        done_fn: Optional[Callable[[str, str, int], bool]] = None
    ):
        """Initialize Python step plugin.

        Args:
            reward_fn: Function to compute reward from (stdout, stderr, return_code)
            done_fn: Function to determine if episode is done
        """
        self.reward_fn = reward_fn or self._default_reward
        self.done_fn = done_fn or self._default_done

    def setup(self, env) -> None:
        """Setup plugin."""
        logger.info("Configured Python step execution")

    def _default_reward(self, stdout: str, stderr: str, return_code: int) -> float:
        """Default reward: 1.0 if success, 0.0 if error."""
        return 1.0 if return_code == 0 else 0.0

    def _default_done(self, stdout: str, stderr: str, return_code: int) -> bool:
        """Default done: episode not done after single step."""
        return False

    def step(self, action: str, runtime: RuntimeContext) -> StepResult:
        """Execute Python code.

        Args:
            action: Python code to execute
            runtime: Runtime context

        Returns:
            StepResult
        """
        try:
            # Execute Python code using python -c
            command = f'python -c "{action}"'
            stdout, stderr, return_code = runtime.execute(command)

            # Compute reward and done
            reward = self.reward_fn(stdout, stderr, return_code)
            done = self.done_fn(stdout, stderr, return_code)

            observation = Observation(
                text=stdout if stdout else stderr,
                metadata={
                    "stdout": stdout,
                    "stderr": stderr,
                    "return_code": return_code
                }
            )

            return StepResult(
                observation=observation,
                reward=reward,
                done=done,
                info={
                    "return_code": return_code,
                    "code": action
                }
            )

        except Exception as e:
            logger.error(f"Error executing Python code: {e}")
            return StepResult(
                observation=Observation(
                    text=f"Error: {str(e)}",
                    error=str(e),
                    metadata={"error": str(e)}
                ),
                reward=0.0,
                done=True,
                info={"error": str(e)}
            )


@PluginRegistry.register("custom_step")
class CustomStepPlugin(StepPlugin):
    """Plugin for custom step execution logic.

    Example:
        def my_step(action, runtime):
            # Custom logic here
            return StepResult(...)

        env.use(CustomStepPlugin(my_step))
    """

    def __init__(self, step_fn: Callable[[str, RuntimeContext], StepResult]):
        """Initialize custom step plugin.

        Args:
            step_fn: Function that takes (action, runtime) and returns StepResult
        """
        self.step_fn = step_fn

    def setup(self, env) -> None:
        """Setup plugin."""
        logger.info("Configured custom step execution")

    def step(self, action: str, runtime: RuntimeContext) -> StepResult:
        """Execute custom step function.

        Args:
            action: Action to execute
            runtime: Runtime context

        Returns:
            StepResult
        """
        try:
            return self.step_fn(action, runtime)
        except Exception as e:
            logger.error(f"Error in custom step function: {e}")
            return StepResult(
                observation=Observation(
                    text=f"Error: {str(e)}",
                    error=str(e)
                ),
                reward=0.0,
                done=True,
                info={"error": str(e)}
            )
