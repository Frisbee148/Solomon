from app.api.v1.dashboard import router as dashboard_router
from app.api.v1.experiments import router as experiments_router
from app.api.v1.health import root_router as health_root_router
from app.api.v1.health import v1_router as health_v1_router
from app.api.v1.papers import router as papers_router
from app.api.v1.query import router as query_router
from app.api.v1.retrieve import router as retrieve_router
from app.api.v1.router import v1_router
from app.api.v1.telemetry import router as telemetry_router

__all__ = [
    "dashboard_router",
    "experiments_router",
    "health_root_router",
    "health_v1_router",
    "papers_router",
    "query_router",
    "retrieve_router",
    "telemetry_router",
    "v1_router",
]
