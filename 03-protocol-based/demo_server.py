#!/usr/bin/env python3
"""Demo FastAPI server for protocol-based environment.

Run with:
    uvicorn demo_server:app --reload

Then visit:
    http://localhost:8000
    http://localhost:8000/docs
"""

import sys
from pathlib import Path

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent / "src"))

from rlenv_protocol_based import create_server
from rlenv_protocol_based.example import BashEnv

# Create environment - no inheritance required!
env = BashEnv()

# Create server - works with any Environment protocol implementer
app = create_server(env)


if __name__ == "__main__":
    import uvicorn

    print("\n" + "=" * 70)
    print("Starting Protocol-Based RL Environment Server")
    print("=" * 70)
    print(f"\nEnvironment: {env.name}")
    print(f"Max turns: {env.max_turns}")
    print("\nServer starting at: http://localhost:8000")
    print("API docs at: http://localhost:8000/docs")
    print("\nPress Ctrl+C to stop")
    print("=" * 70 + "\n")

    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
