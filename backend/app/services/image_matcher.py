"""Per-topic FAISS-backed diagram metadata store and candidate image retrieval."""

from __future__ import annotations

import json
import re
from pathlib import Path

import faiss

from app.schemas.models import ImageCandidate, ImageMetadata
from app.services.vector_store import EmbeddingService, InvalidTopicIdError, validate_topic_id

_SAFE_IMAGE_FILENAME_RE = re.compile(r"^[a-zA-Z0-9_-]+\.png$")


def validate_image_filename(filename: str) -> str:
    """Validate an extracted PNG filename against path traversal."""
    cleaned = filename.strip()
    if not _SAFE_IMAGE_FILENAME_RE.match(cleaned) or Path(cleaned).name != cleaned:
        raise InvalidTopicIdError("Invalid image filename.")
    return cleaned


class ImageMatcher:
    """Persists per-topic diagram metadata/FAISS indices and retrieves top candidates."""

    def __init__(self, storage_dir: Path, embedding_service: EmbeddingService) -> None:
        self._storage_dir = storage_dir
        self._embedding_service = embedding_service
        self._storage_dir.mkdir(parents=True, exist_ok=True)

    def _topic_dir(self, topic_id: str) -> Path:
        safe_id = validate_topic_id(topic_id)
        topic_dir = (self._storage_dir / safe_id).resolve()
        if topic_dir.parent != self._storage_dir.resolve():
            raise InvalidTopicIdError("Resolved topic path escapes storage directory.")
        return topic_dir

    def _images_dir(self, topic_id: str) -> Path:
        return self._topic_dir(topic_id) / "images"

    def resolve_image_path(self, topic_id: str, filename: str) -> Path:
        """Safely resolve storage/{topicId}/images/{filename} without traversal."""
        safe_topic = validate_topic_id(topic_id)
        safe_name = validate_image_filename(filename)
        images_dir = self._images_dir(safe_topic).resolve()
        candidate = (images_dir / safe_name).resolve()
        if candidate.parent != images_dir:
            raise InvalidTopicIdError("Resolved image path escapes topic images directory.")
        return candidate

    @staticmethod
    def _format_searchable_text(item: ImageMetadata) -> str:
        keywords = ", ".join(item.keywords)
        if keywords:
            return f"{item.title}. Keywords: {keywords}. {item.description}"
        return f"{item.title}. {item.description}"

    @staticmethod
    def _image_url(topic_id: str, filename: str) -> str:
        return f"/storage/{topic_id}/images/{filename}"

    def _to_candidate(
        self,
        topic_id: str,
        item: ImageMetadata,
        score: float | None = None,
    ) -> ImageCandidate:
        return ImageCandidate(
            id=item.id,
            filename=item.filename,
            page=item.page,
            title=item.title,
            keywords=item.keywords,
            description=item.description,
            url=self._image_url(topic_id, item.filename),
            score=score,
        )

    def build_and_save(self, topic_id: str, items: list[ImageMetadata]) -> int:
        """Persist images.json and (when non-empty) build/save images.faiss for a topic."""
        safe_id = validate_topic_id(topic_id)
        topic_dir = self._topic_dir(safe_id)
        topic_dir.mkdir(parents=True, exist_ok=True)

        images_json_path = topic_dir / "images.json"
        images_faiss_path = topic_dir / "images.faiss"

        payload = [item.model_dump() for item in items]
        images_json_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        if not items:
            images_faiss_path.unlink(missing_ok=True)
            return 0

        corpus = [self._format_searchable_text(item) for item in items]
        vectors = self._embedding_service.encode(corpus)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(images_faiss_path))
        return len(items)

    def load_images(self, topic_id: str) -> list[ImageCandidate]:
        """Load persisted diagram metadata for a topic with resolved /storage URLs."""
        safe_id = validate_topic_id(topic_id)
        images_json_path = self._topic_dir(safe_id) / "images.json"
        if not images_json_path.is_file():
            return []

        raw = json.loads(images_json_path.read_text(encoding="utf-8"))
        items = [ImageMetadata.model_validate(entry) for entry in raw]
        return [self._to_candidate(safe_id, item, score=None) for item in items]

    def retrieve_candidates(
        self,
        topic_id: str,
        query: str,
        top_k: int = 2,
        min_score: float | None = None,
    ) -> list[ImageCandidate]:
        """Return up to top_k candidate diagrams for topic_id above min_score."""
        cleaned = query.strip()
        if not cleaned:
            return []

        safe_id = validate_topic_id(topic_id)
        topic_dir = self._topic_dir(safe_id)
        images_json_path = topic_dir / "images.json"
        images_faiss_path = topic_dir / "images.faiss"
        if not images_json_path.is_file() or not images_faiss_path.is_file():
            return []

        raw = json.loads(images_json_path.read_text(encoding="utf-8"))
        items = [ImageMetadata.model_validate(entry) for entry in raw]
        if not items:
            return []

        index = faiss.read_index(str(images_faiss_path))
        if index.ntotal == 0:
            return []

        query_vec = self._embedding_service.encode([cleaned])
        k = min(top_k, index.ntotal, len(items))
        scores, indices = index.search(query_vec, k)

        candidates: list[ImageCandidate] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(items):
                continue
            numeric_score = float(score)
            if min_score is not None and numeric_score < min_score:
                continue
            item = items[idx]
            try:
                image_path = self.resolve_image_path(safe_id, item.filename)
            except InvalidTopicIdError:
                continue
            if not image_path.is_file():
                continue
            candidates.append(self._to_candidate(safe_id, item, score=numeric_score))
        return candidates
