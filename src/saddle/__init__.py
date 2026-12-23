import uvicorn


def main() -> None:
    """CLI entrypoint (`uv run saddle`) launching the Saddle FastAPI server."""
    uvicorn.run("saddle.main:app", host="0.0.0.0", port=8000)
