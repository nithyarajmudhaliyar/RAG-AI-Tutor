"""FastAPI route handlers for PDF upload, grounded tutor chat, and per-topic images."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse

from app.core.config import Settings, get_settings
from app.schemas.models import (
    ChatRequest,
    ChatResponse,
    TopicImagesResponse,
    UploadResponse,
)
from app.services.image_matcher import ImageMatcher
from app.services.pdf_parser import (
    InvalidPdfError,
    extract_and_chunk_pdf,
    extract_pdf_images,
)
from app.services.tutor_service import (
    TutorConfigurationError,
    TutorGenerationError,
    TutorService,
)
from app.services.vector_store import (
    FaissVectorStore,
    InvalidTopicIdError,
    TopicNotFoundError,
    get_embedding_service,
    slugify_topic_id,
    validate_topic_id,
)

_HTTP_422 = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)
_HTTP_413 = getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413)

router = APIRouter(tags=["AI Tutor"])


def _get_services(request: Request) -> tuple[Settings, FaissVectorStore, ImageMatcher, TutorService]:
    """Resolve initialized services from app state, with lazy fallback for tests."""
    state = request.app.state
    settings: Settings = getattr(state, "settings", None) or get_settings()
    vector_store: FaissVectorStore | None = getattr(state, "vector_store", None)
    image_matcher: ImageMatcher | None = getattr(state, "image_matcher", None)
    tutor_service: TutorService | None = getattr(state, "tutor_service", None)

    if vector_store is None or image_matcher is None or tutor_service is None:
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
        state.settings = settings
        state.vector_store = vector_store
        state.image_matcher = image_matcher
        state.tutor_service = tutor_service

    return settings, vector_store, image_matcher, tutor_service


@router.get("/health")
def health_check() -> dict[str, str]:
    """Basic liveness check endpoint."""
    return {"status": "ok"}


@router.post("/upload", response_model=UploadResponse, response_model_by_alias=True)
async def upload_pdf(
    file: UploadFile = File(...),
    topic_id: str | None = Form(default=None),
    topicId: str | None = Form(default=None),
    services: tuple[Settings, FaissVectorStore, ImageMatcher, TutorService] = Depends(
        _get_services
    ),
) -> UploadResponse:
    """Extract text & diagrams, caption images via vision LLM, and persist FAISS indices."""
    settings, vector_store, _, tutor_service = services

    filename = (file.filename or "").strip()
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .pdf files are supported.",
        )

    raw_topic = (topicId or topic_id or "").strip()
    try:
        resolved_topic_id = (
            validate_topic_id(raw_topic) if raw_topic else slugify_topic_id(filename)
        )
    except InvalidTopicIdError as exc:
        raise HTTPException(
            status_code=_HTTP_422,
            detail=str(exc),
        ) from exc

    max_bytes = settings.max_upload_mb * 1024 * 1024
    pdf_bytes = await file.read(max_bytes + 1)
    if len(pdf_bytes) > max_bytes:
        raise HTTPException(
            status_code=_HTTP_413,
            detail=f"PDF exceeds maximum upload size of {settings.max_upload_mb} MB.",
        )

    try:
        parsed = extract_and_chunk_pdf(
            pdf_bytes,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            min_extracted_chars=settings.min_extracted_chars,
        )
        images_output_dir = vector_store.topic_images_dir(resolved_topic_id)
        extracted_images = extract_pdf_images(
            pdf_bytes,
            output_dir=images_output_dir,
            max_images=settings.max_extracted_images,
        )
    except InvalidPdfError as exc:
        raise HTTPException(
            status_code=_HTTP_422,
            detail=str(exc),
        ) from exc

    try:
        image_count = tutor_service.index_topic_images(
            topic_id=resolved_topic_id,
            extracted_images=extracted_images,
            page_texts=parsed.page_texts,
        )
    except TutorConfigurationError as exc:
        for img in extracted_images:
            img.file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except TutorGenerationError as exc:
        for img in extracted_images:
            img.file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    chunk_count = vector_store.build_and_save(resolved_topic_id, parsed.chunks)
    return UploadResponse(
        topic_id=resolved_topic_id,
        filename=filename,
        page_count=parsed.page_count,
        chunk_count=chunk_count,
        images=image_count,
        message=(
            f"Indexed {chunk_count} chunks and {image_count} diagram(s) across "
            f"{parsed.extracted_pages} page(s) for topic '{resolved_topic_id}'."
        ),
    )


@router.post("/chat", response_model=ChatResponse, response_model_by_alias=True)
def chat_with_tutor(
    payload: ChatRequest,
    services: tuple[Settings, FaissVectorStore, ImageMatcher, TutorService] = Depends(
        _get_services
    ),
) -> ChatResponse:
    """Answer a student question grounded in the topic's indexed PDF chunks."""
    _, _, _, tutor_service = services
    try:
        topic_id = validate_topic_id(payload.topic_id)
    except InvalidTopicIdError as exc:
        raise HTTPException(
            status_code=_HTTP_422,
            detail=str(exc),
        ) from exc

    question = payload.question.strip()
    if not question:
        raise HTTPException(
            status_code=_HTTP_422,
            detail="Question must not be empty.",
        )

    try:
        return tutor_service.answer_question(topic_id=topic_id, question=question)
    except TopicNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except TutorConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except TutorGenerationError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@router.get(
    "/images/{topicId}",
    response_model=TopicImagesResponse,
    response_model_by_alias=True,
)
def get_topic_images(
    topicId: str,
    services: tuple[Settings, FaissVectorStore, ImageMatcher, TutorService] = Depends(
        _get_services
    ),
) -> TopicImagesResponse:
    """Return extracted diagram metadata for an indexed topic."""
    _, vector_store, image_matcher, _ = services
    try:
        safe_topic_id = validate_topic_id(topicId)
    except InvalidTopicIdError as exc:
        raise HTTPException(
            status_code=_HTTP_422,
            detail=str(exc),
        ) from exc

    if not vector_store.topic_exists(safe_topic_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Topic '{safe_topic_id}' not found. Upload a PDF for this topic first.",
        )

    return TopicImagesResponse(
        topic_id=safe_topic_id,
        images=image_matcher.load_images(safe_topic_id),
    )


@router.get("/storage/{topicId}/images/{filename}")
def serve_topic_image(
    topicId: str,
    filename: str,
    services: tuple[Settings, FaissVectorStore, ImageMatcher, TutorService] = Depends(
        _get_services
    ),
) -> FileResponse:
    """Safely serve extracted topic PNG diagrams with strict path validation."""
    _, _, image_matcher, _ = services
    try:
        image_path = image_matcher.resolve_image_path(topicId, filename)
    except InvalidTopicIdError as exc:
        raise HTTPException(
            status_code=_HTTP_422,
            detail=str(exc),
        ) from exc

    if not image_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Diagram image not found.",
        )

    return FileResponse(path=image_path, media_type="image/png")
