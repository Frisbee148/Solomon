from pathlib import Path

import httpx
import pytest

from app.config import Settings
from app.main import create_app


@pytest.mark.asyncio
async def test_spa_mount_serves_frontend_and_preserves_api_404(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text(
        "<!doctype html><html><body><div id='root'>SOLOMON_SPA</div></body></html>",
        encoding="utf-8",
    )
    (assets_dir / "bundle.js").write_text("console.log('solomon');", encoding="utf-8")
    outside_secret = tmp_path / "secret.txt"
    outside_secret.write_text("TOP_SECRET", encoding="utf-8")

    settings = Settings(database_url="postgresql+psycopg://unused:unused@localhost:5434/unused")
    app = create_app(settings=settings, otel_exporter="none", frontend_dist_dir=dist_dir)

    @app.get("/api/v1/late-route")
    async def late_route() -> dict[str, str]:
        return {"status": "reachable"}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        late_resp = await client.get("/api/v1/late-route")
        assert late_resp.status_code == 200
        assert late_resp.json() == {"status": "reachable"}
        root_resp = await client.get("/")
        assert root_resp.status_code == 200
        assert "text/html" in root_resp.headers["content-type"]
        assert "SOLOMON_SPA" in root_resp.text

        route_resp = await client.get("/dashboard/compare")
        assert route_resp.status_code == 200
        assert "SOLOMON_SPA" in route_resp.text

        asset_resp = await client.get("/assets/bundle.js")
        assert asset_resp.status_code == 200
        assert "solomon" in asset_resp.text

        missing_asset = await client.get("/assets/missing.js")
        assert missing_asset.status_code == 404
        assert "SOLOMON_SPA" not in missing_asset.text

        api_missing = await client.get("/api/v1/nonexistent")
        assert api_missing.status_code == 404
        assert "application/json" in api_missing.headers["content-type"]
        assert "SOLOMON_SPA" not in api_missing.text

        traversal = await client.get("/%2e%2e/secret.txt")
        assert "TOP_SECRET" not in traversal.text

        health_resp = await client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        metrics_resp = await client.get("/metrics")
        assert metrics_resp.status_code == 200

        openapi_resp = await client.get("/openapi.json")
        assert openapi_resp.status_code == 200
        assert "application/json" in openapi_resp.headers["content-type"]
