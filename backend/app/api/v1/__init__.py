from app.api.v1.papers import router as papers_router
from app.api.v1.query import router as query_router
from app.api.v1.retrieve import router as retrieve_router

__all__ = ["papers_router", "query_router", "retrieve_router"]
