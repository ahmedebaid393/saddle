import os

import uvicorn


def main() -> None:
    """CLI entrypoint (`uv run saddle`) launching the Saddle FastAPI server."""
    host = os.environ.get("SADDLE_HOST", "127.0.0.1")
    port = int(os.environ.get("SADDLE_PORT", "8000"))
    uvicorn.run("saddle.main:app", host=host, port=port)
