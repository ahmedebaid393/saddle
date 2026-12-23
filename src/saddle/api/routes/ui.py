from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["ui"])

_INDEX_HTML = (Path(__file__).resolve().parents[2] / "ui" / "index.html").read_text(
    encoding="utf-8"
)


@router.get("/ui", response_class=HTMLResponse, include_in_schema=False)
async def reviewer_console() -> HTMLResponse:
    return HTMLResponse(content=_INDEX_HTML)
