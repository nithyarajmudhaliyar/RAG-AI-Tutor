"""Pydantic v2 schemas for API requests, responses, and internal service models."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class ChunkRecord(BaseModel):
    """Persisted text chunk extracted from a specific PDF page."""

    chunk_id: str
    page: int
    text: str


class RetrievedChunk(ChunkRecord):
    """Chunk returned by FAISS similarity search with its cosine similarity score."""

    score: float


class ExtractedImage(BaseModel):
    """Embedded image extracted from a PDF page and persisted as PNG."""

    filename: str
    page: int
    file_path: Path


class ImageMetadataDraft(BaseModel):
    """Structured metadata returned by the vision LLM for an extracted diagram."""

    is_educational_diagram: bool = Field(
        default=True,
        description=(
            "Set false ONLY for obvious non-educational artifacts such as QR codes, "
            "barcodes, bare copyright/ISBN text, standalone publisher logos, or blank/corrupted "
            "crops. Set true for all textbook figures, sketches, photos, charts, and diagrams "
            "(even if they include text labels or nearby caption/prose text)."
        ),
    )
    title: str = Field(description="Concise descriptive title for the diagram.")
    keywords: list[str] = Field(
        default_factory=list,
        description="3 to 8 concise technical terms or labels depicted in the diagram.",
    )
    description: str = Field(
        description=(
            "1 to 3 clear sentences describing what the diagram shows and how its "
            "labeled components relate to concepts on the page."
        )
    )


class CaptionBatchInput(BaseModel):
    """Input payload for captioning one image crop within a multimodal batch."""

    crop_id: str
    page: int
    image_bytes: bytes
    page_text: str


class BatchImageCaptionItem(ImageMetadataDraft):
    """Structured metadata for a single diagram crop inside a batch vision response."""

    crop_id: str = Field(
        description="Exact crop_id string provided immediately before this image."
    )


class BatchImageCaptionOutput(BaseModel):
    """Batch structured output returned by the vision LLM across multiple image crops."""

    items: list[BatchImageCaptionItem] = Field(default_factory=list)


class ImageMetadata(BaseModel):
    """Persisted per-topic diagram metadata stored in storage/{topicId}/images.json."""

    id: str
    filename: str
    page: int
    title: str
    keywords: list[str] = Field(default_factory=list)
    description: str


class ImageCandidate(BaseModel):
    """Candidate diagram with resolved URL and optional similarity score."""

    id: str
    filename: str
    page: int | None = None
    title: str
    keywords: list[str] = Field(default_factory=list)
    description: str
    url: str
    score: float | None = None


class SelectedImage(BaseModel):
    """Diagram selected to accompany a tutor answer."""

    id: str
    page: int | None = None
    title: str
    description: str
    url: str
    score: float | None = None
    reason: str | None = None


class Citation(BaseModel):
    """Source excerpt citation supporting a tutor answer."""

    model_config = ConfigDict(populate_by_name=True)

    chunk_id: str = Field(..., alias="chunkId")
    page: int
    score: float
    snippet: str


class UploadResponse(BaseModel):
    """Response returned after parsing and indexing an uploaded PDF."""

    model_config = ConfigDict(populate_by_name=True)

    topic_id: str = Field(..., alias="topicId")
    filename: str
    page_count: int = Field(..., alias="pageCount")
    chunk_count: int = Field(..., alias="chunkCount")
    images: int
    message: str


class ChatRequest(BaseModel):
    """Incoming student question scoped to an uploaded PDF topic."""

    model_config = ConfigDict(populate_by_name=True)

    topic_id: str = Field(..., min_length=1, max_length=64, alias="topicId")
    question: str = Field(..., min_length=1, max_length=2000)


class TutorLLMOutput(BaseModel):
    """Structured JSON schema enforced on the LLM tutor response."""

    answered_from_context: bool = Field(
        description=(
            "True whenever the provided PDF text excerpts cover the question or concept "
            "(even if a requested diagram/image is unavailable). Set false ONLY when the "
            "PDF text excerpts themselves cannot answer the question."
        )
    )
    answer: str = Field(
        description=(
            "Clear, student-friendly explanation grounded strictly in the PDF excerpts, "
            "or a polite refusal explaining what text information is missing from the PDF."
        )
    )
    cited_pages: list[int] = Field(
        default_factory=list,
        description="1-based page numbers from the provided context that support the answer.",
    )
    selected_image_id: str | None = Field(
        default=None,
        description=(
            "Exact ID of one provided candidate diagram if it directly illustrates the "
            "answer; otherwise null when no candidate diagram matches or none are provided."
        ),
    )
    image_reason: str | None = Field(
        default=None,
        description="Brief one-sentence explanation of why the selected diagram helps, or null.",
    )


class ChatResponse(BaseModel):
    """Tutor chat response returned to the frontend."""

    model_config = ConfigDict(populate_by_name=True)

    topic_id: str = Field(..., alias="topicId")
    answer: str
    refused: bool
    cited_pages: list[int] = Field(default_factory=list, alias="citedPages")
    citations: list[Citation] = Field(default_factory=list)
    image: SelectedImage | None = None
    top_score: float | None = Field(default=None, alias="topScore")


class TopicImagesResponse(BaseModel):
    """Response for GET /images/{topicId}."""

    model_config = ConfigDict(populate_by_name=True)

    topic_id: str = Field(..., alias="topicId")
    images: list[ImageCandidate]
