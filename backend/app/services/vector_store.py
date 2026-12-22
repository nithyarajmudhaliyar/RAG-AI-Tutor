"""Local embedding generation and per-topic FAISS vector store persistence."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.schemas.models import ChunkRecord, RetrievedChunk

_TOPIC_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class InvalidTopicIdError(ValueError):
    """Raised when a topicId contains invalid or unsafe characters."""


class TopicNotFoundError(FileNotFoundError):
    """Raised when no persisted FAISS index exists for the requested topicId."""


def validate_topic_id(topic_id: str) -> str:
    """Validate topicId as a safe directory slug to prevent path traversal."""
    cleaned = topic_id.strip()
    if not _TOPIC_ID_RE.match(cleaned):
        raise InvalidTopicIdError(
            "topicId must be 1-64 characters containing only letters, numbers, hyphens, or underscores."
        )
    return cleaned


def slugify_topic_id(raw_name: str) -> str:
    """Derive a valid topicId slug from a filename or user label."""
    stem = Path(raw_name).stem.lower()
    slug = re.sub(r"[^a-z0-9_-]+", "_", stem).strip("_-")
    return slug[:64] or "topic"


class EmbeddingService:
    """Wrapper around SentenceTransformer producing L2-normalized float32 embeddings."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: SentenceTransformer | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode strings into contiguous L2-normalized float32 vectors."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        model = self._get_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        array = np.ascontiguousarray(vectors, dtype=np.float32)
        faiss.normalize_L2(array)
        return array


@lru_cache(maxsize=4)
def get_embedding_service(model_name: str) -> EmbeddingService:
    """Cache embedding model instance per model name across vector and image services."""
    return EmbeddingService(model_name=model_name)


class FaissVectorStore:
    """Persists and queries per-topic FAISS IndexFlatIP indices and chunk metadata."""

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

    def topic_images_dir(self, topic_id: str) -> Path:
        """Return validated storage/{topicId}/images directory path."""
        return self._topic_dir(topic_id) / "images"

    def topic_exists(self, topic_id: str) -> bool:
        """Check whether both index.faiss and chunks.json exist for topic_id."""
        topic_dir = self._topic_dir(topic_id)
        return (topic_dir / "index.faiss").is_file() and (topic_dir / "chunks.json").is_file()

    def build_and_save(self, topic_id: str, chunks: list[ChunkRecord]) -> int:
        """Embed chunks, build a FAISS IndexFlatIP index, and persist to disk."""
        if not chunks:
            raise ValueError("Cannot build a vector store from an empty chunk list.")

        topic_dir = self._topic_dir(topic_id)
        topic_dir.mkdir(parents=True, exist_ok=True)

        embeddings = self._embedding_service.encode([chunk.text for chunk in chunks])
        dimension = embeddings.shape[1]

        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)

        index_path = topic_dir / "index.faiss"
        chunks_path = topic_dir / "chunks.json"

        faiss.write_index(index, str(index_path))
        payload = [chunk.model_dump() for chunk in chunks]
        chunks_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        return len(chunks)

    def load_chunks(self, topic_id: str) -> list[ChunkRecord]:
        """Load persisted chunk metadata for a topic."""
        topic_dir = self._topic_dir(topic_id)
        chunks_path = topic_dir / "chunks.json"
        if not chunks_path.is_file():
            raise TopicNotFoundError(f"No indexed PDF found for topic '{topic_id}'.")

        raw = json.loads(chunks_path.read_text(encoding="utf-8"))
        return [ChunkRecord.model_validate(item) for item in raw]

    def search(self, topic_id: str, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Search a topic's FAISS index and return top_k chunks sorted by score."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        topic_dir = self._topic_dir(topic_id)
        index_path = topic_dir / "index.faiss"
        chunks_path = topic_dir / "chunks.json"
        if not index_path.is_file() or not chunks_path.is_file():
            raise TopicNotFoundError(f"No indexed PDF found for topic '{topic_id}'.")

        index = faiss.read_index(str(index_path))
        chunks = self.load_chunks(topic_id)
        if index.ntotal == 0 or not chunks:
            return []

        query_vec = self._embedding_service.encode([cleaned_query])
        k = min(top_k, index.ntotal, len(chunks))
        scores, indices = index.search(query_vec, k)

        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(chunks):
                continue
            chunk = chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    page=chunk.page,
                    text=chunk.text,
                    score=float(score),
                )
            )
        return results
