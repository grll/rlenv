"""
FastAPI server for RL environments.

Provides HTTP API for:
- Running episodes
- Batch processing
- Environment inspection
- Trajectory retrieval
"""

from typing import Optional, List, Dict, Any
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn

from .env import Env
from .runner import EpisodeRunner, simple_agent
from .runtime import RuntimeManager
from .types import Task, Trajectory, EpisodeConfig, BatchConfig


# ============================================================================
# Request/Response Models
# ============================================================================

class TaskRequest(BaseModel):
    """Request to run a single episode."""
    task_id: str
    prompt: str
    metadata: Dict[str, Any] = {}
    agent_type: str = "simple"  # simple, random, custom
    max_turns: Optional[int] = None
    timeout: Optional[int] = None


class BatchRequest(BaseModel):
    """Request to run batch episodes."""
    num_episodes: int = 10
    parallel: int = 1
    shuffle: bool = True
    agent_type: str = "simple"


class EpisodeResponse(BaseModel):
    """Response for a single episode."""
    task_id: str
    success: bool
    total_reward: float
    num_steps: int
    metadata: Dict[str, Any]


class BatchResponse(BaseModel):
    """Response for batch execution."""
    num_episodes: int
    success_rate: float
    avg_reward: float
    avg_steps: float


class EnvInfo(BaseModel):
    """Environment information."""
    name: str
    max_turns: int
    timeout: int
    has_runtime_fn: bool
    has_dataset_fn: bool
    has_reset_fn: bool
    has_step_fn: bool
    metadata: Dict[str, Any]


# ============================================================================
# Server Implementation
# ============================================================================

class EnvServer:
    """
    FastAPI server for an RL environment.

    Provides REST API for running episodes and managing environments.
    """

    def __init__(self, env: Env, host: str = "0.0.0.0", port: int = 8000):
        """
        Initialize server.

        Args:
            env: Environment to serve
            host: Server host
            port: Server port
        """
        self.env = env
        self.host = host
        self.port = port

        self.runtime_manager = RuntimeManager()
        self.runner = EpisodeRunner(env, self.runtime_manager)

        self.app = FastAPI(
            title=f"{env.name} Environment API",
            description="RL Environment HTTP API",
            version="0.1.0"
        )

        # Store trajectories in memory
        self.trajectories: Dict[str, Trajectory] = {}
        self.batch_jobs: Dict[str, Dict[str, Any]] = {}

        self._setup_routes()

    def _setup_routes(self):
        """Setup API routes."""

        @self.app.get("/")
        async def root():
            """Root endpoint."""
            return {
                "name": self.env.name,
                "status": "running",
                "endpoints": [
                    "/info",
                    "/episode",
                    "/batch",
                    "/trajectories",
                    "/health"
                ]
            }

        @self.app.get("/health")
        async def health():
            """Health check endpoint."""
            return {"status": "healthy"}

        @self.app.get("/info", response_model=EnvInfo)
        async def get_info():
            """Get environment information."""
            return EnvInfo(
                name=self.env.name,
                max_turns=self.env.max_turns,
                timeout=self.env.timeout,
                has_runtime_fn=self.env.runtime_fn is not None,
                has_dataset_fn=self.env.dataset_fn is not None,
                has_reset_fn=self.env.reset_fn is not None,
                has_step_fn=self.env.step_fn is not None,
                metadata=self.env.metadata
            )

        @self.app.post("/episode", response_model=EpisodeResponse)
        async def run_episode(request: TaskRequest):
            """Run a single episode."""
            try:
                # Create task
                task = Task(
                    id=request.task_id,
                    prompt=request.prompt,
                    metadata=request.metadata
                )

                # Create episode config
                episode_config = EpisodeConfig(
                    max_turns=request.max_turns or self.env.max_turns,
                    timeout=request.timeout or self.env.timeout
                )

                # Get agent
                agent_fn = self._get_agent(request.agent_type)

                # Run episode
                trajectory = self.runner.run_episode(
                    task=task,
                    agent_fn=agent_fn,
                    config=episode_config,
                    save_trajectory=False
                )

                # Store trajectory
                self.trajectories[task.id] = trajectory

                return EpisodeResponse(
                    task_id=trajectory.task.id,
                    success=trajectory.success,
                    total_reward=trajectory.total_reward,
                    num_steps=len(trajectory.steps),
                    metadata=trajectory.metadata
                )

            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.post("/batch", response_model=BatchResponse)
        async def run_batch(request: BatchRequest, background_tasks: BackgroundTasks):
            """Run batch episodes."""
            if not self.env.dataset_fn:
                raise HTTPException(
                    status_code=400,
                    detail="Environment does not have a dataset function"
                )

            try:
                # Create batch config
                batch_config = BatchConfig(
                    num_episodes=request.num_episodes,
                    parallel=request.parallel,
                    shuffle=request.shuffle
                )

                # Get agent
                agent_fn = self._get_agent(request.agent_type)

                # Run batch
                trajectories = self.runner.run_batch(
                    agent_fn=agent_fn,
                    batch_config=batch_config
                )

                # Store trajectories
                for traj in trajectories:
                    self.trajectories[traj.task.id] = traj

                # Calculate stats
                success_rate = sum(t.success for t in trajectories) / len(trajectories)
                avg_reward = sum(t.total_reward for t in trajectories) / len(trajectories)
                avg_steps = sum(len(t.steps) for t in trajectories) / len(trajectories)

                return BatchResponse(
                    num_episodes=len(trajectories),
                    success_rate=success_rate,
                    avg_reward=avg_reward,
                    avg_steps=avg_steps
                )

            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.get("/trajectories")
        async def list_trajectories():
            """List all stored trajectories."""
            return {
                "count": len(self.trajectories),
                "task_ids": list(self.trajectories.keys())
            }

        @self.app.get("/trajectories/{task_id}")
        async def get_trajectory(task_id: str):
            """Get a specific trajectory."""
            if task_id not in self.trajectories:
                raise HTTPException(status_code=404, detail="Trajectory not found")

            trajectory = self.trajectories[task_id]
            return trajectory.to_dict()

        @self.app.delete("/trajectories/{task_id}")
        async def delete_trajectory(task_id: str):
            """Delete a trajectory."""
            if task_id not in self.trajectories:
                raise HTTPException(status_code=404, detail="Trajectory not found")

            del self.trajectories[task_id]
            return {"status": "deleted", "task_id": task_id}

        @self.app.post("/reset")
        async def reset():
            """Reset server state."""
            self.trajectories.clear()
            self.batch_jobs.clear()
            return {"status": "reset"}

    def _get_agent(self, agent_type: str):
        """Get agent function by type."""
        if agent_type == "simple":
            return simple_agent
        elif agent_type == "random":
            actions = ["action1", "action2", "action3"]
            from .runner import random_agent
            return lambda obs: random_agent(obs, actions)
        else:
            # Default to simple
            return simple_agent

    def run(self):
        """Run the server."""
        uvicorn.run(
            self.app,
            host=self.host,
            port=self.port,
            log_level="info"
        )

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - cleanup."""
        self.runtime_manager.stop_all()


def create_server(
    env: Env,
    host: str = "0.0.0.0",
    port: int = 8000
) -> EnvServer:
    """
    Create a FastAPI server for an environment.

    Args:
        env: Environment to serve
        host: Server host
        port: Server port

    Returns:
        EnvServer instance

    Example:
        >>> env = simple_env("my_env", "python:3.11", "tasks.jsonl", "/step")
        >>> server = create_server(env)
        >>> server.run()
    """
    return EnvServer(env, host, port)


# ============================================================================
# CLI for running server
# ============================================================================

def serve_env(env: Env, host: str = "0.0.0.0", port: int = 8000):
    """
    Convenience function to serve an environment.

    Args:
        env: Environment to serve
        host: Server host
        port: Server port
    """
    server = create_server(env, host, port)
    print(f"Starting {env.name} server on {host}:{port}")
    server.run()
