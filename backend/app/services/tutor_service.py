"""Tutor orchestration service: RAG retrieval, refusal gate, LLM wrapper, and batched vision captioning."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Protocol

from google import genai
from google.genai import types

from app.core.config import Settings
from app.schemas.models import (
    BatchImageCaptionItem,
    BatchImageCaptionOutput,
    CaptionBatchInput,
    ChatResponse,
    Citation,
    ExtractedImage,
    ImageCandidate,
    ImageMetadata,
    ImageMetadataDraft,
    RetrievedChunk,
    SelectedImage,
    TutorLLMOutput,
)
from app.services.image_matcher import ImageMatcher
from app.services.vector_store import FaissVectorStore, TopicNotFoundError

logger = logging.getLogger(__name__)


class TutorConfigurationError(RuntimeError):
    """Raised when the configured LLM provider is missing required credentials."""


class TutorGenerationError(RuntimeError):
    """Raised when the LLM provider fails to produce a valid structured response."""


class LLMProvider(Protocol):
    """Provider-agnostic interface for structured tutor QA and batched diagram captioning."""

    def generate_tutor_response(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> TutorLLMOutput:
        """Generate a structured TutorLLMOutput from grounded prompt inputs."""

    def caption_images_batch(
        self,
        items: list[CaptionBatchInput],
    ) -> list[BatchImageCaptionItem]:
        """Generate structured diagram metadata for a batch of extracted image crops."""


class GeminiLLMProvider:
    """Google Gemini structured-output implementation via the google-genai SDK."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-3.5-flash-lite",
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        retry_base_delay: float = 1.5,
    ) -> None:
        self._api_key = api_key.strip()
        self._model_name = model_name
        self._timeout_ms = max(1000, int(timeout_seconds * 1000))
        self._max_retries = max(1, max_retries)
        self._retry_base_delay = max(0.0, retry_base_delay)
        self._client: genai.Client | None = None

    def _get_client(self) -> genai.Client:
        if not self._api_key or self._api_key == "your_gemini_api_key_here":
            raise TutorConfigurationError(
                "GEMINI_API_KEY is not configured. Set a valid key in backend/.env."
            )
        if self._client is None:
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=self._timeout_ms),
            )
        return self._client

    @staticmethod
    def _is_retryable_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(
            token in msg
            for token in (
                "429",
                "resource_exhausted",
                "rate limit",
                "quota",
                "503",
                "unavailable",
                "timeout",
            )
        )

    def _call_with_retry(self, operation_name: str, fn):
        last_exc: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                return fn()
            except TutorConfigurationError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < self._max_retries and self._is_retryable_error(exc):
                    delay = self._retry_base_delay * (2 ** (attempt - 1))
                    logger.warning(
                        "%s failed with retryable error (attempt %d/%d); retrying in %.1fs: %s",
                        operation_name,
                        attempt,
                        self._max_retries,
                        delay,
                        exc,
                    )
                    if delay > 0:
                        time.sleep(delay)
                    continue
                break
        raise TutorGenerationError(f"{operation_name} failed: {last_exc}") from last_exc

    @staticmethod
    def _parse_structured_response(response: object, schema_cls: type):
        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            if isinstance(parsed, schema_cls):
                return parsed
            return schema_cls.model_validate(parsed)

        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            raise TutorGenerationError("Gemini returned an empty response.")

        try:
            return schema_cls.model_validate_json(raw_text)
        except Exception as exc:
            raise TutorGenerationError(
                f"Gemini returned malformed JSON that did not match {schema_cls.__name__}."
            ) from exc

    @staticmethod
    def _summarize_page_context(page_text: str, max_chars: int = 900) -> str:
        """Keep any Fig./Figure captions prominent alongside surrounding page text."""
        compact = " ".join(page_text.split())
        if not compact:
            return "No page text available."
        fig_lines = re.findall(
            r"(?:Fig\.?|Figure)\s*\d+(?:\.\d+)*\s*[:.\-—)]?\s*[^.?!]{0,140}[.?!]?",
            compact,
            re.IGNORECASE,
        )
        prefix = f"Figure captions on page: {' | '.join(fig_lines[:4])}\n" if fig_lines else ""
        remaining = max(200, max_chars - len(prefix))
        return f"{prefix}{compact[:remaining]}"

    def generate_tutor_response(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> TutorLLMOutput:
        client = self._get_client()
        response = self._call_with_retry(
            "Gemini API request",
            lambda: client.models.generate_content(
                model=self._model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    # Kept at 0.2 for swappable-model compatibility behind LLMProvider;
                    # gemini-3.5-flash-lite relies on closed-book prompting, Pydantic
                    # response schemas, and its default minimal thinking budget.
                    temperature=0.2,
                    response_mime_type="application/json",
                    response_schema=TutorLLMOutput,
                ),
            ),
        )
        return self._parse_structured_response(response, TutorLLMOutput)

    def caption_images_batch(
        self,
        items: list[CaptionBatchInput],
    ) -> list[BatchImageCaptionItem]:
        """Caption multiple image crops in a single multimodal Gemini structured call."""
        if not items:
            return []

        client = self._get_client()
        contents: list[object] = [
            f"Analyze the following {len(items)} image crop(s) extracted from a study PDF. "
            "Return one JSON entry in `items` for EACH crop_id listed below, matching each "
            "`crop_id` string exactly."
        ]
        for item in items:
            context_snippet = self._summarize_page_context(item.page_text)
            contents.append(
                f"\n--- Image crop_id='{item.crop_id}' (Page {item.page}) ---\n"
                f"{context_snippet}"
            )
            contents.append(
                types.Part.from_bytes(data=item.image_bytes, mime_type="image/png")
            )

        response = self._call_with_retry(
            "Gemini batch vision captioning",
            lambda: client.models.generate_content(
                model=self._model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=_CAPTION_SYSTEM_PROMPT,
                    # Kept at 0.2 for swappable-model compatibility; schema + batch prompts
                    # keep gemini-3.5-flash-lite output fast and deterministic.
                    temperature=0.2,
                    response_mime_type="application/json",
                    response_schema=BatchImageCaptionOutput,
                ),
            ),
        )
        batch_output: BatchImageCaptionOutput = self._parse_structured_response(
            response, BatchImageCaptionOutput
        )
        return batch_output.items

    def caption_image(
        self,
        image_bytes: bytes,
        page_text: str,
    ) -> ImageMetadataDraft:
        """Single-image convenience wrapper backed by caption_images_batch."""
        results = self.caption_images_batch(
            [
                CaptionBatchInput(
                    crop_id="single_crop",
                    page=1,
                    image_bytes=image_bytes,
                    page_text=page_text,
                )
            ]
        )
        if not results:
            raise TutorGenerationError("Gemini returned no caption items.")
        first = results[0]
        return ImageMetadataDraft(
            is_educational_diagram=first.is_educational_diagram,
            title=first.title,
            keywords=first.keywords,
            description=first.description,
        )


_SYSTEM_PROMPT = """You are a patient, accurate AI science and study tutor.
Your rules are strict:
1. Answer ONLY using the provided PDF excerpts. Do NOT rely on outside knowledge or invent facts.
2. NEVER refuse the question just because a diagram or image is missing or no candidate diagram matches. If the user asks to explain a concept "with an image" or asks for a diagram that is not among the Candidate Diagrams (or none are available), you MUST still explain the concept thoroughly using the retrieved PDF text excerpts, set "answered_from_context" to true, and set "selected_image_id" and "image_reason" to null (you may briefly note that no matching diagram was available in the excerpts).
3. Set "answered_from_context" to false (triggering a refusal) ONLY when the retrieved PDF text excerpts themselves do not contain enough information to answer the concept or question; in that case, politely state what is missing in "answer", set "cited_pages" to [], and set "selected_image_id" and "image_reason" to null.
4. When answering from the excerpts, list only the exact page numbers from the excerpts that support your answer in "cited_pages".
5. If candidate diagrams are provided and one of them directly illustrates the concept you are explaining, set "selected_image_id" to that diagram's exact id and provide a brief one-sentence "image_reason". Otherwise set both to null. Never invent an image id."""

_CAPTION_SYSTEM_PROMPT = """You generate educational metadata and filter obvious non-content for batches of image crops extracted from study PDFs.
For EACH provided crop_id, examine the image together with its page text/captions and return an entry with:
- crop_id: exact crop_id string provided before the image
- is_educational_diagram: set to false ONLY for obvious non-educational artifacts: QR codes, barcodes, bare copyright/ISBN text, standalone publisher/school logos, or completely blank/corrupted boxes. Set to true for ALL textbook figures, sketches, photos, charts, schematics, and diagrams (even if they contain labels or nearby caption/prose text).
- title: short, clear diagram title (5-12 words)
- keywords: 3 to 8 important terms, labels, or concepts visible or directly depicted
- description: 1 to 3 factual sentences explaining what the diagram illustrates."""


class TutorService:
    """Orchestrates diagram captioning, RAG retrieval, refusal gating, and image selection."""

    def __init__(
        self,
        settings: Settings,
        vector_store: FaissVectorStore,
        image_matcher: ImageMatcher,
        llm_provider: LLMProvider | None = None,
    ) -> None:
        self._settings = settings
        self._vector_store = vector_store
        self._image_matcher = image_matcher
        self._llm_provider = llm_provider or GeminiLLMProvider(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )

    @staticmethod
    def _build_fallback_image_metadata(img: ExtractedImage, page_text: str) -> ImageMetadata:
        """Build searchable metadata from page/caption text if vision captioning fails."""
        compact = " ".join(page_text.split())
        fig_match = re.search(
            r"((?:Fig\.?|Figure)\s*\d+(?:\.\d+)*\s*[:.\-—)]?\s*[^.?!]{0,140}[.?!]?)",
            compact,
            re.IGNORECASE,
        )
        title = (
            fig_match.group(1).strip()
            if fig_match
            else f"Figure from page {img.page}"
        )
        snippet = compact[:320] if compact else f"Diagram extracted from page {img.page}."
        keywords = [
            word.strip(".,:;()[]\"'")
            for word in title.split()
            if len(word.strip(".,:;()[]\"'")) >= 4
        ][:6]
        return ImageMetadata(
            id=Path(img.filename).stem,
            filename=img.filename,
            page=img.page,
            title=title[:120],
            keywords=keywords,
            description=snippet,
        )

    def index_topic_images(
        self,
        topic_id: str,
        extracted_images: list[ExtractedImage],
        page_texts: dict[int, str],
    ) -> int:
        """Caption extracted PDF images in batches via vision LLM, filter, and index."""
        if not extracted_images:
            return self._image_matcher.build_and_save(topic_id, [])

        batch_size = max(1, self._settings.caption_batch_size)
        metadata_items: list[ImageMetadata] = []

        for start in range(0, len(extracted_images), batch_size):
            batch_imgs = extracted_images[start : start + batch_size]
            batch_inputs = [
                CaptionBatchInput(
                    crop_id=Path(img.filename).stem,
                    page=img.page,
                    image_bytes=img.file_path.read_bytes(),
                    page_text=page_texts.get(img.page, ""),
                )
                for img in batch_imgs
            ]

            by_crop_id: dict[str, BatchImageCaptionItem] = {}
            try:
                batch_results = self._llm_provider.caption_images_batch(batch_inputs)
                by_crop_id = {item.crop_id.strip(): item for item in batch_results if item.crop_id}
            except TutorConfigurationError:
                raise
            except TutorGenerationError as exc:
                logger.warning(
                    "Batch captioning failed for %d image(s) (pages %s); using page-text fallback: %s",
                    len(batch_imgs),
                    sorted({img.page for img in batch_imgs}),
                    exc,
                )

            for img in batch_imgs:
                crop_id = Path(img.filename).stem
                result = by_crop_id.get(crop_id)
                if result is None:
                    if by_crop_id:
                        logger.warning(
                            "Vision batch omitted crop_id '%s' (page %d); using page-text fallback.",
                            crop_id,
                            img.page,
                        )
                    metadata_items.append(
                        self._build_fallback_image_metadata(img, page_texts.get(img.page, ""))
                    )
                    continue

                if not result.is_educational_diagram:
                    logger.warning(
                        "Discarding non-educational image %s (page %d): %s",
                        img.filename,
                        img.page,
                        result.title,
                    )
                    img.file_path.unlink(missing_ok=True)
                    continue

                metadata_items.append(
                    ImageMetadata(
                        id=crop_id,
                        filename=img.filename,
                        page=img.page,
                        title=result.title.strip() or f"Diagram from page {img.page}",
                        keywords=[kw.strip() for kw in result.keywords if kw.strip()],
                        description=result.description.strip()
                        or f"Educational figure extracted from page {img.page}.",
                    )
                )

        return self._image_matcher.build_and_save(topic_id, metadata_items)

    @staticmethod
    def _build_prompt(
        question: str,
        chunks: list[RetrievedChunk],
        image_candidates: list[ImageCandidate],
    ) -> str:
        excerpt_blocks = [
            f"[Excerpt {idx} | Page {chunk.page} | Chunk {chunk.chunk_id} | Score {chunk.score:.3f}]\n{chunk.text}"
            for idx, chunk in enumerate(chunks, start=1)
        ]

        if image_candidates:
            diagram_blocks = [
                f"- id: {img.id} (page {img.page})\n  title: {img.title}\n  description: {img.description}"
                for img in image_candidates
            ]
            diagrams_section = "\n".join(diagram_blocks)
        else:
            diagrams_section = "None available for this question."

        return (
            f"Student Question:\n{question.strip()}\n\n"
            f"Retrieved PDF Excerpts:\n" + "\n\n".join(excerpt_blocks) + "\n\n"
            f"Candidate Diagrams (choose at most one id, or null):\n{diagrams_section}"
        )

    @staticmethod
    def _format_snippet(text: str, max_len: int = 220) -> str:
        compact = " ".join(text.split())
        if len(compact) <= max_len:
            return compact
        return compact[: max_len - 3].rstrip() + "..."

    def answer_question(self, topic_id: str, question: str) -> ChatResponse:
        """Run grounded RAG QA with refusal gating and optional automatic diagram selection."""
        if not self._vector_store.topic_exists(topic_id):
            raise TopicNotFoundError(
                f"Topic '{topic_id}' has not been indexed yet. Please upload a PDF first."
            )

        retrieved_chunks = self._vector_store.search(
            topic_id=topic_id,
            query=question,
            top_k=self._settings.top_k,
        )
        top_score = retrieved_chunks[0].score if retrieved_chunks else 0.0

        # Deterministic similarity refusal gate before calling the LLM.
        if not retrieved_chunks or top_score < self._settings.similarity_threshold:
            return ChatResponse(
                topic_id=topic_id,
                answer=(
                    "I could not find relevant information in the uploaded PDF to answer that question. "
                    "Please try asking about a topic covered in your document."
                ),
                refused=True,
                cited_pages=[],
                citations=[],
                image=None,
                top_score=round(top_score, 4),
            )

        image_candidates = self._image_matcher.retrieve_candidates(
            topic_id=topic_id,
            query=question,
            top_k=self._settings.image_top_k,
            min_score=self._settings.image_similarity_threshold,
        )

        user_prompt = self._build_prompt(
            question=question,
            chunks=retrieved_chunks,
            image_candidates=image_candidates,
        )
        llm_output = self._llm_provider.generate_tutor_response(
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        if not llm_output.answered_from_context:
            return ChatResponse(
                topic_id=topic_id,
                answer=llm_output.answer.strip()
                or "The uploaded PDF excerpts do not contain enough information to answer this question.",
                refused=True,
                cited_pages=[],
                citations=[],
                image=None,
                top_score=round(top_score, 4),
            )

        available_pages = {chunk.page for chunk in retrieved_chunks}
        valid_cited_pages = sorted(
            {page for page in llm_output.cited_pages if page in available_pages}
        )
        if not valid_cited_pages:
            valid_cited_pages = [retrieved_chunks[0].page]

        cited_page_set = set(valid_cited_pages)
        supporting_chunks = [c for c in retrieved_chunks if c.page in cited_page_set]
        if not supporting_chunks:
            supporting_chunks = retrieved_chunks[:2]

        citations = [
            Citation(
                chunk_id=chunk.chunk_id,
                page=chunk.page,
                score=round(chunk.score, 4),
                snippet=self._format_snippet(chunk.text),
            )
            for chunk in supporting_chunks
        ]

        selected_image: SelectedImage | None = None
        if llm_output.selected_image_id:
            candidate_by_id = {candidate.id: candidate for candidate in image_candidates}
            matched = candidate_by_id.get(llm_output.selected_image_id)
            if matched is not None:
                selected_image = SelectedImage(
                    id=matched.id,
                    page=matched.page,
                    title=matched.title,
                    description=matched.description,
                    url=matched.url,
                    score=round(matched.score, 4) if matched.score is not None else None,
                    reason=llm_output.image_reason,
                )

        return ChatResponse(
            topic_id=topic_id,
            answer=llm_output.answer.strip(),
            refused=False,
            cited_pages=valid_cited_pages,
            citations=citations,
            image=selected_image,
            top_score=round(top_score, 4),
        )
