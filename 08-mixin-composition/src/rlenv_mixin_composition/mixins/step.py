"""Step behavior mixins for different interaction patterns."""

import re
import json
from typing import Dict, List, Optional, Any
from ..types import Task, Observation, StepResult, RuntimeContext


class HTTPStepMixin:
    """Mixin for environments that interact via HTTP API."""

    step_endpoint: str = "/step"
    reset_endpoint: str = "/reset"
    http_timeout: int = 30
    http_headers: Dict[str, str] = {}

    def reset(self, task: Task, runtime: RuntimeContext) -> Observation:
        """Reset via HTTP endpoint."""
        import requests

        if not runtime.main_url:
            raise RuntimeError("Runtime not ready: no main_url")

        url = f"{runtime.main_url.rstrip('/')}/{self.reset_endpoint.lstrip('/')}"

        try:
            resp = requests.post(
                url,
                json={"task_id": task.id, "prompt": task.prompt, "metadata": task.metadata},
                timeout=self.http_timeout,
                headers=self.http_headers,
            )
            resp.raise_for_status()
            data = resp.json()

            return Observation(
                content=data.get("observation", task.prompt),
                metadata=data.get("metadata", {}),
            )
        except requests.RequestException as e:
            return Observation(
                content=f"Error resetting environment: {e}",
                metadata={"error": str(e)},
            )

    def step(self, action: str, runtime: RuntimeContext) -> StepResult:
        """Execute step via HTTP endpoint."""
        import requests

        if not runtime.main_url:
            raise RuntimeError("Runtime not ready: no main_url")

        url = f"{runtime.main_url.rstrip('/')}/{self.step_endpoint.lstrip('/')}"

        try:
            resp = requests.post(
                url,
                json={"action": action},
                timeout=self.http_timeout,
                headers=self.http_headers,
            )
            resp.raise_for_status()
            data = resp.json()

            return StepResult(
                observation=Observation(
                    content=data.get("observation", ""),
                    metadata=data.get("obs_metadata", {}),
                ),
                reward=data.get("reward", 0.0),
                done=data.get("done", False),
                truncated=data.get("truncated", False),
                info=data.get("info", {}),
            )
        except requests.RequestException as e:
            return StepResult(
                observation=Observation(
                    content=f"Error executing action: {e}",
                    metadata={"error": str(e)},
                ),
                reward=0.0,
                done=True,
                info={"error": str(e)},
            )


class CodeExecutionMixin:
    """Mixin for code execution environments."""

    execution_endpoint: str = "/execute"
    supported_languages: List[str] = ["python"]
    code_timeout: int = 30
    extract_code_blocks: bool = True

    def step(self, action: str, runtime: RuntimeContext) -> StepResult:
        """Execute code from action."""
        import requests

        if not runtime.main_url:
            raise RuntimeError("Runtime not ready: no main_url")

        # Extract code from action
        code = self.extract_code(action) if self.extract_code_blocks else action

        url = f"{runtime.main_url.rstrip('/')}/{self.execution_endpoint.lstrip('/')}"

        try:
            resp = requests.post(
                url,
                json={"code": code, "timeout": self.code_timeout},
                timeout=self.code_timeout + 5,
            )
            resp.raise_for_status()
            data = resp.json()

            # Check execution status
            success = data.get("success", False)
            stdout = data.get("stdout", "")
            stderr = data.get("stderr", "")
            error = data.get("error")

            observation_content = stdout
            if stderr:
                observation_content += f"\n[stderr]\n{stderr}"
            if error:
                observation_content += f"\n[error]\n{error}"

            return StepResult(
                observation=Observation(
                    content=observation_content,
                    metadata={
                        "success": success,
                        "exit_code": data.get("exit_code", 0),
                    }
                ),
                reward=1.0 if success else 0.0,
                done=False,  # Environment decides when done
                info=data,
            )
        except requests.RequestException as e:
            return StepResult(
                observation=Observation(
                    content=f"Execution error: {e}",
                    metadata={"error": str(e)},
                ),
                reward=0.0,
                done=True,
                info={"error": str(e)},
            )

    def extract_code(self, action: str) -> str:
        """
        Extract code from markdown code blocks.

        Supports:
        ```python
        code here
        ```

        or

        ```
        code here
        ```
        """
        # Try to find code blocks
        patterns = [
            r'```(?:python|py)\n(.*?)```',  # ```python ... ```
            r'```\n(.*?)```',  # ``` ... ```
        ]

        for pattern in patterns:
            match = re.search(pattern, action, re.DOTALL)
            if match:
                return match.group(1).strip()

        # No code block found, return action as-is
        return action.strip()


class MultiTurnConversationMixin:
    """Mixin for multi-turn conversation tracking."""

    def __init__(self):
        super().__init__()
        self._history: List[Dict[str, str]] = []
        self._turn_count: int = 0

    def reset(self, task: Task, runtime: RuntimeContext) -> Observation:
        """Reset conversation history."""
        self._history = []
        self._turn_count = 0

        # Call parent reset or default reset
        obs = self._do_reset(task, runtime)

        # Add initial observation to history
        self._history.append({
            "role": "environment",
            "content": obs.content,
        })

        return obs

    def step(self, action: str, runtime: RuntimeContext) -> StepResult:
        """Step with conversation tracking."""
        self._turn_count += 1

        # Add action to history
        self._history.append({
            "role": "assistant",
            "content": action,
        })

        # Execute step
        result = self._do_step(action, runtime)

        # Add observation to history
        self._history.append({
            "role": "environment",
            "content": result.observation.content,
        })

        # Add history to result metadata
        result.info["conversation_history"] = self._history.copy()
        result.info["turn_count"] = self._turn_count

        return result

    def _do_reset(self, task: Task, runtime: RuntimeContext) -> Observation:
        """Internal reset - call super() or provide default."""
        if hasattr(super(), 'reset'):
            # Call the next mixin's reset
            return super().reset(task, runtime)
        else:
            # Default reset
            return Observation(content=task.prompt)

    def _do_step(self, action: str, runtime: RuntimeContext) -> StepResult:
        """Internal step - call super() or raise error."""
        if hasattr(super(), 'step'):
            return super().step(action, runtime)
        else:
            raise NotImplementedError("No step implementation found in mixin chain")

    def get_conversation_history(self) -> List[Dict[str, str]]:
        """Get the conversation history."""
        return self._history.copy()


class ToolCallingMixin:
    """Mixin for environments that support tool/function calling."""

    tools_endpoint: str = "/tools"
    available_tools: Dict[str, Any] = {}

    def __init__(self):
        super().__init__()
        self._tool_call_history: List[Dict[str, Any]] = []

    def step(self, action: str, runtime: RuntimeContext) -> StepResult:
        """Execute action, handling tool calls."""
        import requests

        # Try to parse action as tool call
        tool_call = self._parse_tool_call(action)

        if tool_call:
            # Execute tool call
            return self._execute_tool(tool_call, runtime)
        else:
            # Regular action
            if hasattr(super(), 'step'):
                return super().step(action, runtime)
            else:
                raise NotImplementedError("No step implementation in mixin chain")

    def _parse_tool_call(self, action: str) -> Optional[Dict[str, Any]]:
        """
        Parse action for tool call.

        Expected format:
        TOOL: tool_name
        ARGS: {"arg1": "value1", "arg2": "value2"}
        """
        lines = action.strip().split('\n')
        if len(lines) < 2:
            return None

        tool_line = lines[0].strip()
        args_line = '\n'.join(lines[1:]).strip()

        if not tool_line.startswith('TOOL:'):
            return None

        tool_name = tool_line.split(':', 1)[1].strip()

        # Parse args
        try:
            if args_line.startswith('ARGS:'):
                args_json = args_line.split(':', 1)[1].strip()
                args = json.loads(args_json)
            else:
                args = {}
        except (json.JSONDecodeError, IndexError):
            args = {}

        return {"tool": tool_name, "args": args}

    def _execute_tool(self, tool_call: Dict[str, Any], runtime: RuntimeContext) -> StepResult:
        """Execute a tool call."""
        import requests

        if not runtime.main_url:
            raise RuntimeError("Runtime not ready")

        url = f"{runtime.main_url.rstrip('/')}/{self.tools_endpoint.lstrip('/')}"

        try:
            resp = requests.post(url, json=tool_call, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            self._tool_call_history.append({
                "tool": tool_call["tool"],
                "args": tool_call["args"],
                "result": data,
            })

            return StepResult(
                observation=Observation(
                    content=data.get("output", ""),
                    metadata={"tool_call": tool_call},
                ),
                reward=data.get("reward", 0.0),
                done=data.get("done", False),
                info={"tool_call": tool_call, "tool_result": data},
            )
        except requests.RequestException as e:
            return StepResult(
                observation=Observation(
                    content=f"Tool execution error: {e}",
                    metadata={"error": str(e)},
                ),
                reward=0.0,
                done=True,
                info={"error": str(e)},
            )


class FileSystemMixin:
    """Mixin for file system operations."""

    fs_endpoint: str = "/fs"
    allowed_operations: List[str] = ["read", "write", "list", "delete"]

    def execute_fs_operation(self, operation: str, path: str, content: Optional[str] = None,
                            runtime: RuntimeContext = None) -> Dict[str, Any]:
        """Execute a file system operation."""
        import requests

        if not runtime or not runtime.main_url:
            raise RuntimeError("Runtime not ready")

        if operation not in self.allowed_operations:
            raise ValueError(f"Operation {operation} not allowed")

        url = f"{runtime.main_url.rstrip('/')}/{self.fs_endpoint.lstrip('/')}"

        payload = {
            "operation": operation,
            "path": path,
        }
        if content is not None:
            payload["content"] = content

        try:
            resp = requests.post(url, json=payload, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            return {"success": False, "error": str(e)}


class TestRunnerMixin:
    """Mixin for running tests."""

    test_endpoint: str = "/test"
    test_frameworks: List[str] = ["pytest", "unittest"]

    def run_tests(self, test_code: str, runtime: RuntimeContext) -> Dict[str, Any]:
        """Run tests and return results."""
        import requests

        if not runtime or not runtime.main_url:
            raise RuntimeError("Runtime not ready")

        url = f"{runtime.main_url.rstrip('/')}/{self.test_endpoint.lstrip('/')}"

        try:
            resp = requests.post(
                url,
                json={"test_code": test_code},
                timeout=60,
            )
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            return {
                "success": False,
                "error": str(e),
                "passed": 0,
                "failed": 0,
                "total": 0,
            }
