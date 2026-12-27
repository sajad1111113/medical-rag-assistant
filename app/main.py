"""FastAPI application entrypoint."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import governance_service, ingestion_service, retrieval_service, router
from app.core.config import get_settings
from app.database.local_store import load_knowledge_base, seed_sample_sources_if_empty

settings = get_settings()
STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not os.getenv("PYTEST_CURRENT_TEST"):
        load_knowledge_base(governance_service, ingestion_service)
        seed_sample_sources_if_empty(governance_service, ingestion_service)
        retrieval_service._sync_vectors()
    yield


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Medical Knowledge Base & Clinical AI Assistant (RAG Core)",
    lifespan=lifespan,
)
app.include_router(router, prefix="/api/v1")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def root_redirect() -> RedirectResponse:
    """Redirect root URL to the interactive 3D medical avatar UI."""
    return RedirectResponse(url="/avatar")


@app.get("/avatar", include_in_schema=False)
def serve_avatar_ui() -> FileResponse:
    """Serve the interactive 3D medical pain & symptom avatar UI."""
    return FileResponse(STATIC_DIR / "avatar.html")
