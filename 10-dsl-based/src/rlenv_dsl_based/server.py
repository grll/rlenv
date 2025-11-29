"""FastAPI server for DSL-based RL environments."""

from typing import Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

from .env import Env
from .types import Trajectory


class ResetRequest(BaseModel):
    """Reset request."""
    task_id: Optional[str] = None


class ResetResponse(BaseModel):
    """Reset response."""
    observation: str
    task_id: str
    info: Dict[str, Any]


class StepRequest(BaseModel):
    """Step request."""
    action: str


class StepResponse(BaseModel):
    """Step response."""
    observation: str
    reward: float
    done: bool
    info: Dict[str, Any]


class TrajectoryResponse(BaseModel):
    """Trajectory response."""
    task_id: str
    steps: list
    total_reward: float
    success: bool
    score: Optional[float] = None


class InfoResponse(BaseModel):
    """Environment info response."""
    name: str
    max_turns: int
    num_tasks: int
    current_task: Optional[str]
    current_turn: int
    done: bool


def create_app(env: Env) -> FastAPI:
    """Create FastAPI app for environment."""
    app = FastAPI(
        title=f"RL Environment: {env.name}",
        description="DSL-based RL environment API"
    )

    @app.get("/")
    async def root():
        """Root endpoint."""
        return {
            "name": env.name,
            "status": "running",
            "endpoints": {
                "info": "/info",
                "reset": "/reset",
                "step": "/step",
                "trajectory": "/trajectory"
            }
        }

    @app.get("/info", response_model=InfoResponse)
    async def get_info():
        """Get environment information."""
        return env.get_info()

    @app.post("/reset", response_model=ResetResponse)
    async def reset(request: ResetRequest):
        """Reset environment."""
        try:
            result = env.reset(task_id=request.task_id)
            return ResetResponse(
                observation=result.observation,
                task_id=result.task.id,
                info=result.info
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/step", response_model=StepResponse)
    async def step(request: StepRequest):
        """Execute a step."""
        try:
            result = env.step(request.action)
            return StepResponse(
                observation=result.observation,
                reward=result.reward,
                done=result.done,
                info=result.info
            )
        except RuntimeError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/trajectory", response_model=TrajectoryResponse)
    async def get_trajectory():
        """Get current trajectory."""
        trajectory = env.get_trajectory()
        if not trajectory:
            raise HTTPException(status_code=404, detail="No active trajectory")

        score = env.score_trajectory(trajectory)

        return TrajectoryResponse(
            task_id=trajectory.task_id,
            steps=[
                {
                    "turn": step.turn,
                    "action": step.action,
                    "observation": step.observation,
                    "reward": step.reward,
                    "done": step.done,
                    "info": step.info
                }
                for step in trajectory.steps
            ],
            total_reward=trajectory.total_reward,
            success=trajectory.success,
            score=score
        )

    @app.post("/cleanup")
    async def cleanup():
        """Clean up environment resources."""
        try:
            env.cleanup()
            return {"status": "cleaned"}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    return app


def serve_env(env: Env, host: str = "0.0.0.0", port: int = 8080) -> None:
    """Serve environment via HTTP API."""
    app = create_app(env)
    print(f"\n=== Serving {env.name} on http://{host}:{port} ===\n")
    print(f"Tasks loaded: {len(env.tasks)}")
    print(f"Max turns: {env.max_turns}")
    print(f"\nAPI endpoints:")
    print(f"  GET  /info       - Environment information")
    print(f"  POST /reset      - Reset environment")
    print(f"  POST /step       - Execute action")
    print(f"  GET  /trajectory - Get current trajectory")
    print(f"  POST /cleanup    - Clean up resources")
    print()

    try:
        uvicorn.run(app, host=host, port=port)
    finally:
        env.cleanup()
