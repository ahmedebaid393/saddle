import httpx

from saddle.main import create_app


async def test_reviewer_inbox_ui_serves_html() -> None:
    app = create_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get("/ui")

    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Saddle Governance Console" in resp.text
    assert "HITL Approval Inbox" in resp.text
    assert "Policy Conflicts" in resp.text
    # Ensure Reviewer Inbox UI uses DOM textContent builders, never raw innerHTML interpolation
    assert "innerHTML" not in resp.text
    assert "textContent" in resp.text
