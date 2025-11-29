"""FastAPI server for serving RL environments."""

from typing import Any, Dict, List, Optional
from contextlib import asynccontextmanager
import traceback

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .decorators import EnvironmentDefinition
from .registry import get_registry, list_environments
from .runtime import RuntimeManager
from .types import (
    Action,
    ActionType,
    Observation,
    RuntimeContext,
    StepResult,
    Task,
    Trajectory,
)


# Pydantic models for API
class TaskRequest(BaseModel):
    """Request model for creating a task."""
    task_id: str
    prompt: str
    metadata: Dict[str, Any] = {}


class ActionRequest(BaseModel):
    """Request model for taking an action."""
    episode_id: str
    action_type: str
    content: str
    metadata: Dict[str, Any] = {}


class ResetResponse(BaseModel):
    """Response model for reset endpoint."""
    episode_id: str
    observation: Dict[str, Any]
    task_id: str


class StepResponse(BaseModel):
    """Response model for step endpoint."""
    episode_id: str
    observation: Dict[str, Any]
    reward: float
    done: bool
    truncated: bool
    info: Dict[str, Any]


class TrajectoryResponse(BaseModel):
    """Response model for trajectory endpoint."""
    trajectory: Dict[str, Any]
    score: float


class EnvironmentInfo(BaseModel):
    """Response model for environment info."""
    name: str
    description: Optional[str]
    max_turns: int
    timeout: Optional[int]
    version: str
    tags: List[str]
    author: Optional[str]


class EnvironmentServer:
    """Server for managing RL environment episodes."""

    def __init__(self, env_name: str):
        """
        Initialize the server for a specific environment.

        Args:
            env_name: Name of the environment to serve
        """
        self.env_name = env_name
        self.registry = get_registry()
        self.runtime_manager = RuntimeManager()

        # Get environment definition
        self.env_def = self.registry.get(env_name)
        if not self.env_def:
            raise ValueError(f"Environment '{env_name}' not found in registry")

        # Active episodes
        self.episodes: Dict[str, Dict[str, Any]] = {}

    def _create_episode_id(self, task_id: str) -> str:
        """Generate a unique episode ID."""
        import uuid
        return f"{task_id}-{uuid.uuid4().hex[:8]}"

    def reset(self, task: Task) -> tuple[str, Observation]:
        """
        Reset the environment for a new episode.

        Args:
            task: The task to run

        Returns:
            Tuple of (episode_id, initial_observation)
        """
        # Create environment instance
        env_instance = self.env_def.create_instance()

        # Get runtime config
        runtime_config = self.env_def.runtime_method(env_instance, task)

        # Create runtime
        runtime_ctx = self.runtime_manager.create_runtime(runtime_config, task.id)

        # Call on_ready hook if defined
        if self.env_def.on_ready_method:
            self.env_def.on_ready_method(env_instance, runtime_ctx)

        # Reset environment
        observation = self.env_def.reset_method(env_instance, task, runtime_ctx)

        # Create episode
        episode_id = self._create_episode_id(task.id)
        trajectory = Trajectory(task=task)

        self.episodes[episode_id] = {
            "env_instance": env_instance,
            "runtime_ctx": runtime_ctx,
            "trajectory": trajectory,
            "task": task,
            "turn": 0,
        }

        return episode_id, observation

    def step(self, episode_id: str, action: Action) -> StepResult:
        """
        Take a step in the environment.

        Args:
            episode_id: The episode ID
            action: The action to take

        Returns:
            StepResult with observation, reward, done flag, etc.

        Raises:
            ValueError: If episode_id is invalid
        """
        if episode_id not in self.episodes:
            raise ValueError(f"Invalid episode_id: {episode_id}")

        episode = self.episodes[episode_id]
        env_instance = episode["env_instance"]
        runtime_ctx = episode["runtime_ctx"]
        trajectory = episode["trajectory"]

        # Apply middleware if any
        step_func = self.env_def.step_method
        for middleware in reversed(self.env_def.middleware):
            step_func = middleware(step_func)

        # Execute step
        result = step_func(env_instance, action, runtime_ctx)

        # Update turn count
        episode["turn"] += 1

        # Check for max turns
        if episode["turn"] >= self.env_def.metadata.max_turns:
            result.done = True
            result.truncated = True
            result.info["truncated_reason"] = "max_turns_reached"

        # Add step to trajectory
        trajectory.add_step(action, result)

        # If episode is done, call on_end hook and cleanup
        if result.done:
            if self.env_def.on_end_method:
                self.env_def.on_end_method(env_instance, trajectory)

        return result

    def get_trajectory(self, episode_id: str) -> tuple[Trajectory, float]:
        """
        Get the trajectory and score for an episode.

        Args:
            episode_id: The episode ID

        Returns:
            Tuple of (trajectory, score)

        Raises:
            ValueError: If episode_id is invalid
        """
        if episode_id not in self.episodes:
            raise ValueError(f"Invalid episode_id: {episode_id}")

        episode = self.episodes[episode_id]
        env_instance = episode["env_instance"]
        trajectory = episode["trajectory"]

        # Calculate score
        score = self.env_def.score_method(env_instance, trajectory)

        return trajectory, score

    def cleanup_episode(self, episode_id: str) -> None:
        """
        Clean up an episode and its runtime.

        Args:
            episode_id: The episode ID
        """
        if episode_id in self.episodes:
            episode = self.episodes[episode_id]
            self.runtime_manager.cleanup_runtime(episode["runtime_ctx"])
            del self.episodes[episode_id]

    def cleanup_all(self) -> None:
        """Clean up all active episodes."""
        for episode_id in list(self.episodes.keys()):
            self.cleanup_episode(episode_id)


def create_app(env_name: Optional[str] = None) -> FastAPI:
    """
    Create a FastAPI application for the environment server.

    Args:
        env_name: Optional specific environment name to serve.
                 If None, serves all registered environments.

    Returns:
        FastAPI application
    """
    # Environment servers (one per environment)
    servers: Dict[str, EnvironmentServer] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """Lifespan context manager for startup/shutdown."""
        # Startup
        if env_name:
            servers[env_name] = EnvironmentServer(env_name)
        yield
        # Shutdown
        for server in servers.values():
            server.cleanup_all()

    app = FastAPI(
        title="RL Environment Server",
        description="API for interacting with RL environments",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/")
    def root():
        """Root endpoint."""
        return {
            "message": "RL Environment Server",
            "environments": list_environments(),
        }

    @app.get("/environments", response_model=List[EnvironmentInfo])
    def list_envs():
        """List all available environments."""
        registry = get_registry()
        metadata_list = registry.list_metadata()
        return [
            EnvironmentInfo(
                name=m.name,
                description=m.description,
                max_turns=m.max_turns,
                timeout=m.timeout,
                version=m.version,
                tags=m.tags,
                author=m.author,
            )
            for m in metadata_list
        ]

    @app.get("/environments/{env_name}", response_model=EnvironmentInfo)
    def get_env_info(env_name: str):
        """Get information about a specific environment."""
        registry = get_registry()
        env_def = registry.get(env_name)
        if not env_def:
            raise HTTPException(status_code=404, detail=f"Environment '{env_name}' not found")

        m = env_def.metadata
        return EnvironmentInfo(
            name=m.name,
            description=m.description,
            max_turns=m.max_turns,
            timeout=m.timeout,
            version=m.version,
            tags=m.tags,
            author=m.author,
        )

    @app.post("/environments/{env_name}/reset", response_model=ResetResponse)
    def reset_env(env_name: str, task_req: TaskRequest):
        """Reset an environment with a new task."""
        try:
            # Get or create server for this environment
            if env_name not in servers:
                servers[env_name] = EnvironmentServer(env_name)

            server = servers[env_name]

            # Create task
            task = Task(
                id=task_req.task_id,
                prompt=task_req.prompt,
                metadata=task_req.metadata,
            )

            # Reset environment
            episode_id, observation = server.reset(task)

            return ResetResponse(
                episode_id=episode_id,
                observation={
                    "content": observation.content,
                    "metadata": observation.metadata,
                    "timestamp": observation.timestamp.isoformat(),
                },
                task_id=task.id,
            )

        except Exception as e:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/environments/{env_name}/step", response_model=StepResponse)
    def step_env(env_name: str, action_req: ActionRequest):
        """Take a step in the environment."""
        try:
            if env_name not in servers:
                raise HTTPException(status_code=400, detail=f"No active server for '{env_name}'")

            server = servers[env_name]

            # Create action
            try:
                action_type = ActionType(action_req.action_type)
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid action_type: {action_req.action_type}",
                )

            action = Action(
                type=action_type,
                content=action_req.content,
                metadata=action_req.metadata,
            )

            # Take step
            result = server.step(action_req.episode_id, action)

            return StepResponse(
                episode_id=action_req.episode_id,
                observation={
                    "content": result.observation.content,
                    "metadata": result.observation.metadata,
                    "timestamp": result.observation.timestamp.isoformat(),
                },
                reward=result.reward,
                done=result.done,
                truncated=result.truncated,
                info=result.info,
            )

        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/environments/{env_name}/trajectory/{episode_id}", response_model=TrajectoryResponse)
    def get_trajectory(env_name: str, episode_id: str):
        """Get the trajectory for an episode."""
        try:
            if env_name not in servers:
                raise HTTPException(status_code=400, detail=f"No active server for '{env_name}'")

            server = servers[env_name]
            trajectory, score = server.get_trajectory(episode_id)

            return TrajectoryResponse(
                trajectory=trajectory.to_dict(),
                score=score,
            )

        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=str(e))

    @app.delete("/environments/{env_name}/episode/{episode_id}")
    def cleanup_episode(env_name: str, episode_id: str):
        """Clean up an episode."""
        try:
            if env_name not in servers:
                raise HTTPException(status_code=400, detail=f"No active server for '{env_name}'")

            server = servers[env_name]
            server.cleanup_episode(episode_id)

            return {"message": f"Episode {episode_id} cleaned up"}

        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/shutdown")
    def shutdown():
        """Shutdown the server and cleanup all resources."""
        for server in servers.values():
            server.cleanup_all()
        return {"message": "Server shutting down"}

    return app


def run_server(
    env_name: Optional[str] = None,
    host: str = "0.0.0.0",
    port: int = 8000,
    reload: bool = False,
):
    """
    Run the FastAPI server.

    Args:
        env_name: Optional specific environment name to serve
        host: Host to bind to
        port: Port to bind to
        reload: Enable auto-reload for development
    """
    import uvicorn

    app = create_app(env_name)
    uvicorn.run(app, host=host, port=port, reload=reload)
