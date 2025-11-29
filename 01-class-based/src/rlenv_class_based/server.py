"""FastAPI server generation for RL environments."""

import logging
from typing import Type, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .base import BaseEnv
from .runtime import RuntimeManager
from .types import (
    Task,
    Observation,
    StepResult,
    Trajectory,
    RuntimeContext,
)

logger = logging.getLogger(__name__)


# Request/Response models
class ResetRequest(BaseModel):
    """Request to reset environment with a task."""

    task: dict


class ResetResponse(BaseModel):
    """Response from reset endpoint."""

    observation: dict
    runtime_context: dict


class StepRequest(BaseModel):
    """Request to take a step in the environment."""

    action: str
    task_id: str


class StepResponse(BaseModel):
    """Response from step endpoint."""

    observation: dict
    done: bool
    reward: float
    info: dict
    truncated: bool


class TrajectoryRequest(BaseModel):
    """Request to score a trajectory."""

    trajectory: dict


class TrajectoryResponse(BaseModel):
    """Response from trajectory scoring."""

    score: float


class HealthResponse(BaseModel):
    """Response from health check."""

    status: str
    env_class: str
    active_runtimes: int


def create_server(env_class: Type[BaseEnv]) -> FastAPI:
    """Create a FastAPI server for an environment class.

    This function generates a complete FastAPI application that exposes
    the environment over HTTP. The server manages runtime lifecycles and
    maintains state for active episodes.

    Args:
        env_class: The BaseEnv subclass to serve

    Returns:
        FastAPI application ready to run

    Example:
        ```python
        from rlenv_class_based import create_server
        from my_env import MyEnv

        app = create_server(MyEnv)

        # Run with: uvicorn module:app --host 0.0.0.0 --port 8000
        ```
    """
    app = FastAPI(
        title=f"{env_class.__name__} RL Environment Server",
        description=f"HTTP API for {env_class.__name__} environment",
        version="1.0.0",
    )

    # Initialize environment instance and runtime manager
    env = env_class()
    runtime_manager = RuntimeManager()

    # Store active episodes (task_id -> (task, trajectory, runtime_ctx))
    active_episodes: dict[str, tuple[Task, Trajectory, RuntimeContext]] = {}

    @app.get("/health", response_model=HealthResponse)
    async def health():
        """Health check endpoint."""
        return HealthResponse(
            status="healthy",
            env_class=env_class.__name__,
            active_runtimes=len(runtime_manager.active_runtimes),
        )

    @app.post("/reset", response_model=ResetResponse)
    async def reset(request: ResetRequest):
        """Reset the environment with a new task.

        This endpoint:
        1. Parses the task from the request
        2. Gets the appropriate runtime configuration
        3. Starts the runtime
        4. Calls lifecycle hooks
        5. Resets the environment
        6. Returns the initial observation

        Args:
            request: ResetRequest containing task data

        Returns:
            ResetResponse with initial observation and runtime context
        """
        try:
            # Parse task
            task = Task.from_dict(request.task)

            # Stop existing runtime if any
            if task.id in active_episodes:
                logger.info(f"Stopping existing episode for task {task.id}")
                _, _, old_runtime_ctx = active_episodes[task.id]
                runtime_manager.stop_runtime(task.id)
                del active_episodes[task.id]

            # Get runtime configuration
            runtime_config = env.get_runtime(task)

            # Start runtime
            runtime_ctx = runtime_manager.start_runtime(task.id, runtime_config)

            # Call lifecycle hook
            env.on_runtime_ready(task, runtime_ctx)

            # Reset environment
            observation = env.reset(task, runtime_ctx)

            # Initialize trajectory
            trajectory = Trajectory(
                task=task,
                initial_observation=observation,
                steps=[],
            )

            # Store active episode
            active_episodes[task.id] = (task, trajectory, runtime_ctx)

            return ResetResponse(
                observation=observation.to_dict(),
                runtime_context={
                    "task_id": runtime_ctx.task_id,
                    "runtime_type": runtime_ctx.runtime_type,
                    "main_url": runtime_ctx.main_url,
                    "ports": runtime_ctx.ports,
                },
            )

        except Exception as e:
            logger.error(f"Error in reset: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/step", response_model=StepResponse)
    async def step(request: StepRequest):
        """Execute an action in the environment.

        This endpoint:
        1. Validates the task is active
        2. Executes the action
        3. Records the step in the trajectory
        4. Checks for truncation
        5. Calls episode end hook if done
        6. Returns the step result

        Args:
            request: StepRequest containing action and task_id

        Returns:
            StepResponse with observation, done, reward, and metadata
        """
        try:
            # Validate active episode
            if request.task_id not in active_episodes:
                raise HTTPException(
                    status_code=404,
                    detail=f"No active episode for task {request.task_id}. Call /reset first.",
                )

            task, trajectory, runtime_ctx = active_episodes[request.task_id]

            # Execute step
            result = env.step(request.action, runtime_ctx)

            # Check for truncation
            num_steps = len(trajectory.steps) + 1
            if env.should_truncate(num_steps):
                result.truncated = True
                result.done = True
                logger.info(f"Episode truncated after {num_steps} steps")

            # Add to trajectory
            trajectory.add_step(request.action, result)

            # Call episode end hook if done
            if result.done:
                logger.info(f"Episode completed for task {task.id}")
                env.on_episode_end(task, trajectory, runtime_ctx)

                # Note: We keep the episode active for trajectory retrieval
                # It will be cleaned up on next reset or server shutdown

            return StepResponse(
                observation=result.observation.to_dict(),
                done=result.done,
                reward=result.reward,
                info=result.info,
                truncated=result.truncated,
            )

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error in step: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/trajectory/{task_id}")
    async def get_trajectory(task_id: str):
        """Get the trajectory for a task.

        Args:
            task_id: The task ID to get trajectory for

        Returns:
            Trajectory data as JSON
        """
        if task_id not in active_episodes:
            raise HTTPException(
                status_code=404,
                detail=f"No episode found for task {task_id}",
            )

        _, trajectory, _ = active_episodes[task_id]
        return trajectory.to_dict()

    @app.post("/trajectory/score", response_model=TrajectoryResponse)
    async def score_trajectory(request: TrajectoryRequest):
        """Score a trajectory.

        Args:
            request: TrajectoryRequest containing trajectory data

        Returns:
            TrajectoryResponse with score
        """
        try:
            trajectory = Trajectory.from_dict(request.trajectory)
            score = env.score(trajectory)

            return TrajectoryResponse(score=score)

        except Exception as e:
            logger.error(f"Error scoring trajectory: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/cleanup/{task_id}")
    async def cleanup_task(task_id: str):
        """Cleanup resources for a specific task.

        Args:
            task_id: The task ID to cleanup

        Returns:
            Success message
        """
        if task_id in active_episodes:
            runtime_manager.stop_runtime(task_id)
            del active_episodes[task_id]
            return {"status": "cleaned up", "task_id": task_id}
        else:
            raise HTTPException(
                status_code=404,
                detail=f"No active episode for task {task_id}",
            )

    @app.on_event("shutdown")
    async def shutdown_event():
        """Cleanup all resources on server shutdown."""
        logger.info("Shutting down server, cleaning up runtimes")
        runtime_manager.cleanup_all()
        active_episodes.clear()

    return app
