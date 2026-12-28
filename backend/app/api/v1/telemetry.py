from fastapi import APIRouter, Query, Request

from app.api.v1.papers import SessionDep
from app.observability.telemetry import TelemetryRecorder, get_telemetry_context
from app.schemas.telemetry import TelemetrySummary

router = APIRouter(prefix="/api/v1/telemetry", tags=["telemetry"])


@router.get("/summary", response_model=TelemetrySummary)
async def get_telemetry_summary(
    request: Request,
    session: SessionDep,
    window_hours: int = Query(default=24, ge=1, le=720),
    cold_start: bool | None = Query(default=None),
) -> TelemetrySummary:
    ctx = get_telemetry_context(request)
    recorder = TelemetryRecorder(
        session,
        cost_calculator=ctx.cost_calculator if ctx is not None else None,
        metrics=ctx.metrics if ctx is not None else None,
    )
    return await recorder.summarize(window_hours=window_hours, cold_start=cold_start)
