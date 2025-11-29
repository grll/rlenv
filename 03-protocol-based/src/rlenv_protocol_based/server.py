"""FastAPI server for serving RL environments via HTTP API.

This server works with ANY object implementing the Environment protocol.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from typing import Any
import logging
import uuid
from contextlib import asynccontextmanager

from .types import Task, Observation, Action
from .protocols import Environment
from .runtime import RuntimeManager, RuntimeContext
from .validators import validate_environment, get_protocol_info

logger = logging.getLogger(__name__)


# Request/Response Models
class TaskRequest(BaseModel):
    """Request model for task."""
    id: str | None = None
    description: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ActionRequest(BaseModel):
    """Request model for action."""
    action: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ObservationResponse(BaseModel):
    """Response model for observation."""
    output: str
    metadata: dict[str, Any]
    done: bool


class EpisodeResponse(BaseModel):
    """Response model for episode."""
    episode_id: str
    task: dict[str, Any]
    status: str
    message: str


class StepResponse(BaseModel):
    """Response model for step."""
    observation: ObservationResponse
    reward: float
    done: bool
    truncated: bool
    info: dict[str, Any]


class TrajectoryResponse(BaseModel):
    """Response model for trajectory."""
    task: dict[str, Any]
    steps: list[dict[str, Any]]
    final_reward: float
    metadata: dict[str, Any]


class EnvironmentServer:
    """FastAPI server for an RL environment.

    This server accepts any object implementing the Environment protocol.
    """

    def __init__(self, env: Environment, validate: bool = True):
        """Initialize the server.

        Args:
            env: Environment implementing the Environment protocol
            validate: Whether to validate protocol compliance

        Raises:
            ProtocolValidationError: If env doesn't implement Environment
        """
        if validate:
            validate_environment(env)

        self.env = env
        self.runtime_manager = RuntimeManager()
        self.active_episodes: dict[str, dict[str, Any]] = {}

        # Create FastAPI app with lifespan
        @asynccontextmanager
        async def lifespan(app: FastAPI):
            # Startup
            logger.info(f"Starting server for environment: {self.env.name}")
            yield
            # Shutdown
            logger.info("Shutting down server, cleaning up runtimes...")
            self.runtime_manager.cleanup_all()

        self.app = FastAPI(
            title=f"{self.env.name} RL Environment API",
            description="Protocol-based RL Environment Server",
            version="1.0.0",
            lifespan=lifespan,
        )

        self._setup_routes()

    def _setup_routes(self):
        """Set up API routes."""

        @self.app.get("/")
        def root():
            """Root endpoint with server info."""
            return {
                "name": self.env.name,
                "max_turns": self.env.max_turns,
                "active_episodes": len(self.active_episodes),
                "protocol_info": get_protocol_info(self.env),
            }

        @self.app.get("/health")
        def health():
            """Health check endpoint."""
            return {"status": "healthy", "environment": self.env.name}

        @self.app.post("/episodes/reset", response_model=EpisodeResponse)
        def reset_episode(task_request: TaskRequest):
            """Reset environment with a new task."""
            try:
                # Create task
                task_id = task_request.id or str(uuid.uuid4())
                task = Task(
                    id=task_id,
                    description=task_request.description,
                    metadata=task_request.metadata,
                )

                # Get runtime and create it
                runtime_config = self.env.get_runtime(task)
                runtime = self.runtime_manager.create_runtime(runtime_config, task_id)

                # Reset environment
                observation = self.env.reset(task, runtime)

                # Store episode state
                episode_id = str(uuid.uuid4())
                self.active_episodes[episode_id] = {
                    "task": task,
                    "runtime": runtime,
                    "observation": observation,
                    "steps": [],
                    "turn": 0,
                }

                logger.info(f"Reset episode {episode_id} with task {task_id}")

                return EpisodeResponse(
                    episode_id=episode_id,
                    task={
                        "id": task.id,
                        "description": task.description,
                        "metadata": task.metadata,
                    },
                    status="active",
                    message=f"Episode reset successfully",
                )

            except Exception as e:
                logger.error(f"Error resetting episode: {e}")
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.post("/episodes/{episode_id}/step", response_model=StepResponse)
        def step_episode(episode_id: str, action_request: ActionRequest):
            """Take a step in an active episode."""
            if episode_id not in self.active_episodes:
                raise HTTPException(status_code=404, detail="Episode not found")

            try:
                episode = self.active_episodes[episode_id]
                runtime = episode["runtime"]

                # Check if already done
                if episode["observation"].done:
                    raise HTTPException(
                        status_code=400, detail="Episode already complete"
                    )

                # Check max turns
                if episode["turn"] >= self.env.max_turns:
                    raise HTTPException(
                        status_code=400, detail="Episode max turns reached"
                    )

                # Take step
                step_result = self.env.step(action_request.action, runtime)

                # Record step
                action = Action(
                    content=action_request.action,
                    metadata=action_request.metadata | {"turn": episode["turn"]},
                )
                episode["steps"].append((action, step_result.observation))
                episode["observation"] = step_result.observation
                episode["turn"] += 1

                logger.info(f"Step taken in episode {episode_id}, turn {episode['turn']}")

                return StepResponse(
                    observation=ObservationResponse(
                        output=step_result.observation.output,
                        metadata=step_result.observation.metadata,
                        done=step_result.observation.done,
                    ),
                    reward=step_result.reward,
                    done=step_result.done,
                    truncated=step_result.truncated,
                    info=step_result.info,
                )

            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"Error stepping episode: {e}")
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.get("/episodes/{episode_id}/trajectory", response_model=TrajectoryResponse)
        def get_trajectory(episode_id: str):
            """Get the trajectory for an episode."""
            if episode_id not in self.active_episodes:
                raise HTTPException(status_code=404, detail="Episode not found")

            try:
                episode = self.active_episodes[episode_id]

                # Import here to avoid circular dependency
                from .types import Trajectory

                # Build trajectory
                trajectory = Trajectory(
                    task=episode["task"],
                    steps=episode["steps"],
                    metadata={"turns": episode["turn"]},
                )

                # Score if episode is done
                if episode["observation"].done:
                    trajectory.final_reward = self.env.score(trajectory)
                else:
                    trajectory.final_reward = 0.0

                return TrajectoryResponse(
                    task={
                        "id": trajectory.task.id,
                        "description": trajectory.task.description,
                        "metadata": trajectory.task.metadata,
                    },
                    steps=[
                        {
                            "action": {
                                "content": action.content,
                                "metadata": action.metadata,
                            },
                            "observation": {
                                "output": obs.output,
                                "metadata": obs.metadata,
                                "done": obs.done,
                            },
                        }
                        for action, obs in trajectory.steps
                    ],
                    final_reward=trajectory.final_reward,
                    metadata=trajectory.metadata,
                )

            except Exception as e:
                logger.error(f"Error getting trajectory: {e}")
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.delete("/episodes/{episode_id}")
        def cleanup_episode(episode_id: str, background_tasks: BackgroundTasks):
            """Clean up an episode and its runtime."""
            if episode_id not in self.active_episodes:
                raise HTTPException(status_code=404, detail="Episode not found")

            try:
                episode = self.active_episodes[episode_id]
                runtime = episode["runtime"]

                # Clean up in background
                background_tasks.add_task(self.runtime_manager.cleanup_runtime, runtime)

                # Remove from active episodes
                del self.active_episodes[episode_id]

                logger.info(f"Cleaned up episode {episode_id}")

                return {"status": "cleaned_up", "episode_id": episode_id}

            except Exception as e:
                logger.error(f"Error cleaning up episode: {e}")
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.get("/episodes")
        def list_episodes():
            """List all active episodes."""
            return {
                "episodes": [
                    {
                        "episode_id": episode_id,
                        "task_id": episode["task"].id,
                        "turn": episode["turn"],
                        "done": episode["observation"].done,
                    }
                    for episode_id, episode in self.active_episodes.items()
                ]
            }

        @self.app.get("/tasks")
        def list_tasks(limit: int = 10):
            """List available tasks from the dataset."""
            try:
                tasks = []
                for i, task in enumerate(self.env.get_dataset()):
                    if i >= limit:
                        break
                    tasks.append({
                        "id": task.id,
                        "description": task.description,
                        "metadata": task.metadata,
                    })
                return {"tasks": tasks}
            except Exception as e:
                logger.error(f"Error listing tasks: {e}")
                raise HTTPException(status_code=500, detail=str(e))


def create_server(env: Environment, validate: bool = True) -> FastAPI:
    """Create a FastAPI server for an environment.

    Args:
        env: Environment implementing the Environment protocol
        validate: Whether to validate protocol compliance

    Returns:
        FastAPI application

    Example:
        ```python
        app = create_server(MyEnvironment())
        # Run with: uvicorn module:app --reload
        ```
    """
    server = EnvironmentServer(env, validate)
    return server.app
