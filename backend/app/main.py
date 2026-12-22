"""FastAPI application entrypoint with CORS and per-topic RAG service lifecycle."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import Settings, get_settings
from app.services.image_matcher import ImageMatcher
from app.services.tutor_service import TutorService
from app.services.vector_store import FaissVectorStore, get_embedding_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared RAG services on startup."""
    settings = getattr(app.state, "settings", None) or get_settings()
    settings.storage_path.mkdir(parents=True, exist_ok=True)

    embedding_service = get_embedding_service(settings.embedding_model)
    vector_store = FaissVectorStore(
        storage_dir=settings.storage_path,
        embedding_service=embedding_service,
    )
    image_matcher = ImageMatcher(
        storage_dir=settings.storage_path,
        embedding_service=embedding_service,
    )
    tutor_service = TutorService(
        settings=settings,
        vector_store=vector_store,
        image_matcher=image_matcher,
    )

    app.state.settings = settings
    app.state.vector_store = vector_store
    app.state.image_matcher = image_matcher
    app.state.tutor_service = tutor_service
    yield


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    resolved_settings.storage_path.mkdir(parents=True, exist_ok=True)

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)
    app.include_router(router, prefix="/api", include_in_schema=False)
    return app


app = create_app()
