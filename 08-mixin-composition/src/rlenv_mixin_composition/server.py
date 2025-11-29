"""FastAPI server for serving RL environments."""

import asyncio
import uuid
from typing import Dict, Optional, Any, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .base import BaseEnv
from .runtime import RuntimeManager
from .types import Episode, TrajectoryBatch


# Request/Response models
class ResetRequest(BaseModel):
    """Request to reset environment."""
    task_id: Optional[str] = None


class ResetResponse(BaseModel):
    """Response from reset."""
    observation: str
    task_id: str
    metadata: Dict[str, Any] = {}


class StepRequest(BaseModel):
    """Request to step environment."""
    action: str


class StepResponse(BaseModel):
    """Response from step."""
    observation: str
    reward: float
    done: bool
    truncated: bool = False
    info: Dict[str, Any] = {}


class RolloutRequest(BaseModel):
    """Request to collect a full rollout."""
    task_id: Optional[str] = None
    max_steps: Optional[int] = None
    agent_fn: Optional[str] = None  # For future: remote agent


class RolloutResponse(BaseModel):
    """Response from rollout."""
    episode: Dict[str, Any]
    success: bool
    total_reward: float
    steps: int


class BatchRolloutRequest(BaseModel):
    """Request to collect multiple rollouts."""
    num_episodes: int = 10
    max_steps: Optional[int] = None


class BatchRolloutResponse(BaseModel):
    """Response from batch rollout."""
    batch: Dict[str, Any]
    num_episodes: int
    mean_reward: float
    success_rate: float


# Server state
class ServerState:
    """Global server state."""
    def __init__(self):
        self.env: Optional[BaseEnv] = None
        self.runtime_manager: Optional[RuntimeManager] = None
        self.active_sessions: Dict[str, Dict[str, Any]] = {}
        self.dataset_iterator = None


state = ServerState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown."""
    # Startup
    if state.runtime_manager is None:
        state.runtime_manager = RuntimeManager()

    yield

    # Shutdown
    if state.runtime_manager:
        state.runtime_manager.cleanup_all()


def create_app(env: BaseEnv) -> FastAPI:
    """
    Create FastAPI app for the environment.

    Args:
        env: Environment instance to serve

    Returns:
        FastAPI application
    """
    app = FastAPI(
        title=f"RL Environment: {env.name}",
        description="RL environment server with mixin composition",
        version="1.0.0",
        lifespan=lifespan,
    )

    # Store environment in state
    state.env = env

    @app.get("/")
    async def root():
        """Root endpoint."""
        return {
            "environment": env.name,
            "max_turns": env.max_turns,
            "status": "ready",
        }

    @app.get("/health")
    async def health():
        """Health check endpoint."""
        return {"status": "healthy"}

    @app.post("/reset", response_model=ResetResponse)
    async def reset(request: ResetRequest):
        """
        Reset environment with a new task.

        If task_id is provided, use that task from dataset.
        Otherwise, get next task from dataset iterator.
        """
        if not state.env:
            raise HTTPException(status_code=500, detail="Environment not initialized")

        if not state.runtime_manager:
            state.runtime_manager = RuntimeManager()

        # Get task
        if request.task_id:
            # TODO: Implement task lookup by ID
            raise HTTPException(status_code=501, detail="Task lookup by ID not implemented")
        else:
            # Get next task from dataset
            if state.dataset_iterator is None:
                state.dataset_iterator = state.env.get_dataset()

            try:
                task = next(state.dataset_iterator)
            except StopIteration:
                # Reset iterator
                state.dataset_iterator = state.env.get_dataset()
                task = next(state.dataset_iterator)

        # Get runtime config and start runtime
        runtime_config = state.env.get_runtime(task)
        runtime_ctx = state.runtime_manager.start_runtime(task.id, runtime_config)

        # Reset environment
        obs = state.env.reset(task, runtime_ctx)

        # Create session
        session_id = str(uuid.uuid4())
        state.active_sessions[session_id] = {
            "task": task,
            "runtime_ctx": runtime_ctx,
            "episode": Episode(task=task),
        }

        return ResetResponse(
            observation=obs.content,
            task_id=session_id,
            metadata=obs.metadata,
        )

    @app.post("/step/{session_id}", response_model=StepResponse)
    async def step(session_id: str, request: StepRequest):
        """
        Execute a step in the environment.

        Args:
            session_id: Session ID from reset
            request: Step request with action
        """
        if not state.env:
            raise HTTPException(status_code=500, detail="Environment not initialized")

        session = state.active_sessions.get(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

        task = session["task"]
        runtime_ctx = session["runtime_ctx"]
        episode = session["episode"]

        # Execute step
        result = state.env.step(request.action, runtime_ctx)

        # Compute reward
        reward = state.env.compute_reward(task, request.action, result.info)
        result.reward = reward

        # Check if done
        done = state.env.check_done(task, result.info)
        result.done = done

        # Record step in episode
        episode.add_step(request.action, result.observation, reward)

        # Cleanup if done
        if done:
            episode.success = result.info.get("success", False)
            state.env.cleanup(runtime_ctx)
            state.runtime_manager.stop_runtime(task.id)

        return StepResponse(
            observation=result.observation.content,
            reward=result.reward,
            done=result.done,
            truncated=result.truncated,
            info=result.info,
        )

    @app.post("/rollout", response_model=RolloutResponse)
    async def rollout(request: RolloutRequest):
        """
        Collect a complete rollout/episode.

        This is useful for testing or collecting trajectories with a simple policy.
        """
        if not state.env:
            raise HTTPException(status_code=500, detail="Environment not initialized")

        # Reset
        reset_req = ResetRequest(task_id=request.task_id)
        reset_resp = await reset(reset_req)
        session_id = reset_resp.task_id

        session = state.active_sessions[session_id]
        episode = session["episode"]

        max_steps = request.max_steps or state.env.max_turns

        # Simple random policy for demonstration
        # In practice, this would call an agent
        done = False
        step_count = 0

        while not done and step_count < max_steps:
            # Generate random action (for demonstration)
            action = f"Step {step_count}: Random action"

            # Execute step
            step_req = StepRequest(action=action)
            step_resp = await step(session_id, step_req)

            done = step_resp.done
            step_count += 1

        return RolloutResponse(
            episode=episode.to_dict(),
            success=episode.success,
            total_reward=episode.total_reward,
            steps=episode.steps,
        )

    @app.post("/batch_rollout", response_model=BatchRolloutResponse)
    async def batch_rollout(request: BatchRolloutRequest):
        """
        Collect a batch of rollouts.

        Useful for collecting training data.
        """
        if not state.env:
            raise HTTPException(status_code=500, detail="Environment not initialized")

        batch = TrajectoryBatch()

        for i in range(request.num_episodes):
            rollout_req = RolloutRequest(max_steps=request.max_steps)
            rollout_resp = await rollout(rollout_req)

            # Reconstruct episode from response
            session_list = list(state.active_sessions.values())
            if session_list:
                episode = session_list[-1]["episode"]
                batch.add_episode(episode)

        batch_dict = batch.to_dict()

        return BatchRolloutResponse(
            batch=batch_dict,
            num_episodes=len(batch.episodes),
            mean_reward=batch_dict["mean_reward"],
            success_rate=batch_dict["success_rate"],
        )

    @app.get("/episodes")
    async def list_episodes():
        """List all completed episodes."""
        episodes = []
        for session_id, session in state.active_sessions.items():
            episode = session["episode"]
            if episode.steps > 0:
                episodes.append({
                    "session_id": session_id,
                    "task_id": episode.task.id,
                    "steps": episode.steps,
                    "total_reward": episode.total_reward,
                    "success": episode.success,
                })
        return {"episodes": episodes}

    @app.delete("/session/{session_id}")
    async def delete_session(session_id: str):
        """Delete a session and cleanup runtime."""
        session = state.active_sessions.get(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

        runtime_ctx = session["runtime_ctx"]
        state.runtime_manager.stop_runtime(runtime_ctx.task_id)
        state.active_sessions.pop(session_id)

        return {"status": "deleted"}

    @app.get("/info")
    async def info():
        """Get environment information."""
        return {
            "name": state.env.name,
            "max_turns": state.env.max_turns,
            "active_sessions": len(state.active_sessions),
            "mixins": [cls.__name__ for cls in state.env.__class__.__mro__ if cls.__name__.endswith("Mixin")],
        }

    return app


def run_server(env: BaseEnv, host: str = "0.0.0.0", port: int = 8000):
    """
    Run the server.

    Args:
        env: Environment to serve
        host: Host to bind to
        port: Port to bind to
    """
    import uvicorn

    app = create_app(env)
    uvicorn.run(app, host=host, port=port)
