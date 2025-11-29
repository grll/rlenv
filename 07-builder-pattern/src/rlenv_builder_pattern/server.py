"""FastAPI server for RL environment."""

import logging
from contextlib import asynccontextmanager
from typing import Optional, Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .builder import Env
from .runtime import RuntimeManager
from .runner import EpisodeRunner
from .types import Task, Observation


logger = logging.getLogger(__name__)


# Request/Response models
class ResetRequest(BaseModel):
    """Request to reset environment."""
    task_id: str
    prompt: str
    metadata: dict[str, Any] = {}
    expected_output: Optional[str] = None
    test_cases: list[dict[str, Any]] = []


class ResetResponse(BaseModel):
    """Response from reset."""
    observation: str
    metadata: dict[str, Any] = {}


class StepRequest(BaseModel):
    """Request to step environment."""
    action: str


class StepResponse(BaseModel):
    """Response from step."""
    observation: str
    reward: float
    done: bool
    info: dict[str, Any] = {}
    metadata: dict[str, Any] = {}


class StatusResponse(BaseModel):
    """Environment status."""
    name: str
    ready: bool
    current_task_id: Optional[str] = None
    turn_count: int = 0


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    environment: str


class EnvServer:
    """FastAPI server wrapper for RL environment."""

    def __init__(self, env: Env):
        """Initialize server.

        Args:
            env: Environment to serve
        """
        self.env = env
        self.runtime_manager = RuntimeManager()
        self._current_runtime = None
        self._current_task = None
        self._turn_count = 0
        self.app = self._create_app()

    def _create_app(self) -> FastAPI:
        """Create FastAPI application."""

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            """Lifespan context manager."""
            logger.info(f"Starting {self.env.name} server")
            yield
            logger.info(f"Shutting down {self.env.name} server")
            self._cleanup()

        app = FastAPI(
            title=f"{self.env.name} Environment",
            description="RL Environment Server",
            version="1.0.0",
            lifespan=lifespan
        )

        # Register routes
        app.get("/health")(self.health)
        app.get("/status")(self.status)
        app.post("/reset", response_model=ResetResponse)(self.reset)
        app.post("/step", response_model=StepResponse)(self.step)
        app.post("/cleanup")(self.cleanup)

        return app

    async def health(self) -> HealthResponse:
        """Health check endpoint."""
        return HealthResponse(
            status="healthy",
            environment=self.env.name
        )

    async def status(self) -> StatusResponse:
        """Get environment status."""
        return StatusResponse(
            name=self.env.name,
            ready=self._current_runtime is not None,
            current_task_id=self._current_task.id if self._current_task else None,
            turn_count=self._turn_count
        )

    async def reset(self, request: ResetRequest) -> ResetResponse:
        """Reset environment with new task.

        Args:
            request: Reset request

        Returns:
            Reset response with observation

        Raises:
            HTTPException: If reset fails
        """
        try:
            # Cleanup previous runtime if exists
            if self._current_runtime:
                self.runtime_manager.stop(self._current_runtime)
                self._current_runtime = None

            # Create task
            task = Task(
                id=request.task_id,
                prompt=request.prompt,
                metadata=request.metadata,
                expected_output=request.expected_output,
                test_cases=request.test_cases
            )

            logger.info(f"Resetting environment for task {task.id}")

            # Start runtime
            runtime_config = self.env.get_runtime_config(task)
            self._current_runtime = self.runtime_manager.start(runtime_config)

            # Reset environment
            observation = self.env.reset(task, self._current_runtime)

            self._current_task = task
            self._turn_count = 0

            logger.info(f"Environment reset complete")

            return ResetResponse(
                observation=observation.content,
                metadata=observation.metadata
            )

        except Exception as e:
            logger.error(f"Reset failed: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def step(self, request: StepRequest) -> StepResponse:
        """Execute step in environment.

        Args:
            request: Step request with action

        Returns:
            Step response with observation, reward, done

        Raises:
            HTTPException: If step fails or environment not ready
        """
        if not self._current_runtime:
            raise HTTPException(
                status_code=400,
                detail="Environment not ready. Call /reset first."
            )

        try:
            logger.info(f"Executing step {self._turn_count + 1}")

            # Execute step
            result = self.env.step(request.action)

            self._turn_count += 1

            logger.info(f"Step complete - reward: {result.reward}, done: {result.done}")

            return StepResponse(
                observation=result.observation.content,
                reward=result.reward,
                done=result.done,
                info=result.info,
                metadata=result.observation.metadata
            )

        except Exception as e:
            logger.error(f"Step failed: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    async def cleanup(self) -> dict[str, str]:
        """Cleanup environment.

        Returns:
            Status message
        """
        try:
            self._cleanup()
            return {"status": "cleaned up"}
        except Exception as e:
            logger.error(f"Cleanup failed: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    def _cleanup(self) -> None:
        """Internal cleanup."""
        try:
            if self._current_runtime:
                self.env.cleanup()
                self.runtime_manager.stop(self._current_runtime)
                self._current_runtime = None
                self._current_task = None
                self._turn_count = 0
        except Exception as e:
            logger.warning(f"Cleanup error: {e}")


def create_server(env: Env) -> FastAPI:
    """Create FastAPI server for environment.

    Args:
        env: Environment to serve

    Returns:
        FastAPI application

    Example:
        >>> from rlenv_builder_pattern import env, create_server
        >>> code_env = (
        ...     env("code_execution")
        ...     .with_docker_runtime("python:3.11")
        ...     .with_jsonl_dataset("tasks.jsonl")
        ...     .with_prompt_template("Solve: {{ task.prompt }}")
        ...     .with_http_step("/execute")
        ...     .build()
        ... )
        >>> app = create_server(code_env)
        >>> # Run with: uvicorn module:app
    """
    server = EnvServer(env)
    return server.app


def run_server(env: Env, host: str = "0.0.0.0", port: int = 8000) -> None:
    """Run server for environment.

    Args:
        env: Environment to serve
        host: Host to bind to
        port: Port to bind to

    Example:
        >>> from rlenv_builder_pattern import env, run_server
        >>> code_env = env("code_execution").with_docker_runtime("python:3.11")...
        >>> run_server(code_env, port=8000)
    """
    import uvicorn

    app = create_server(env)
    uvicorn.run(app, host=host, port=port)
