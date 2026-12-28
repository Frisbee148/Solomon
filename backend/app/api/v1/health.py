import time
from typing import Annotated

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse

from app.db.session import DatabaseManager

root_router = APIRouter(tags=["health"])
v1_router = APIRouter(prefix="/api/v1", tags=["health"])


def get_database_manager(request: Request) -> DatabaseManager:
    manager = getattr(request.app.state, "db_manager", None)
    if manager is None:
        raise RuntimeError("Database manager is not configured")
    return manager


DatabaseManagerDep = Annotated[DatabaseManager, Depends(get_database_manager)]


async def _health_response() -> dict[str, str]:
    return {"status": "ok"}


async def _ready_response(request: Request, db_manager: DatabaseManager) -> JSONResponse:
    metrics = getattr(request.app.state, "metrics", None)
    start = time.perf_counter()
    healthy = await db_manager.check_connection()
    if metrics is not None:
        metrics.observe_db_query("health_check", (time.perf_counter() - start) * 1000.0)
    if healthy:
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={"status": "ready", "database": "connected"},
        )
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"status": "not_ready", "database": "unreachable"},
    )


@root_router.get("/health")
async def health_root() -> dict[str, str]:
    return await _health_response()


@v1_router.get("/health")
async def health_v1() -> dict[str, str]:
    return await _health_response()


@root_router.get("/ready")
async def ready_root(
    request: Request,
    db_manager: DatabaseManagerDep,
) -> JSONResponse:
    return await _ready_response(request, db_manager)


@v1_router.get("/ready")
async def ready_v1(
    request: Request,
    db_manager: DatabaseManagerDep,
) -> JSONResponse:
    return await _ready_response(request, db_manager)
