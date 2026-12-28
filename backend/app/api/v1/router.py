from fastapi import APIRouter

from app.api.v1.dashboard import router as dashboard_router
from app.api.v1.experiments import router as experiments_router
from app.api.v1.health import v1_router as health_v1_router
from app.api.v1.papers import router as papers_router
from app.api.v1.query import router as query_router
from app.api.v1.retrieve import router as retrieve_router
from app.api.v1.telemetry import router as telemetry_router

v1_router = APIRouter()
v1_router.include_router(health_v1_router)
v1_router.include_router(papers_router)
v1_router.include_router(retrieve_router)
v1_router.include_router(query_router)
v1_router.include_router(telemetry_router)
v1_router.include_router(experiments_router)
v1_router.include_router(dashboard_router)
