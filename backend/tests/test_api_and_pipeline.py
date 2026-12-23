"""Automated unit and integration tests for dynamic PDF RAG + image extraction pipeline."""

from __future__ import annotations

import io
import json
import sys
import threading
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image as PILImage

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.schemas.models import (  # noqa: E402
    BatchImageCaptionItem,
    CaptionBatchInput,
    ImageMetadataDraft,
    TutorLLMOutput,
)
from app.services.pdf_parser import (  # noqa: E402
    InvalidPdfError,
    extract_and_chunk_pdf,
    extract_pdf_images,
)
from app.services.tutor_service import TutorService  # noqa: E402


def _make_png_bytes(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    """Create deterministic solid-color PNG bytes with optional geometric stripe."""
    img = PILImage.new("RGB", (width, height), color=color)
    # Draw a subtle contrasting block so distinct colors/sizes hash distinctly.
    for x in range(min(20, width)):
        for y in range(min(20, height)):
            img.putpixel((x, y), (255 - color[0], 255 - color[1], 255 - color[2]))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_pdf_with_pymupdf(
    pages: list[dict],
) -> bytes:
    """Build a valid multi-page PDF with text lines and optional embedded PNGs."""
    doc = pymupdf.open()
    for page_spec in pages:
        page = doc.new_page(width=612, height=792)
        y = 60
        for line in page_spec.get("lines", []):
            if line.strip():
                page.insert_text((50, y), line, fontsize=11)
            y += 18
        for idx, img_bytes in enumerate(page_spec.get("images", [])):
            top = 260 + idx * 220
            rect = pymupdf.Rect(50, top, 320, min(760, top + 180))
            page.insert_image(rect, stream=img_bytes)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class StubLLMProvider:
    """Deterministic offline stub implementing both QA and vision captioning."""

    def __init__(
        self,
        output: TutorLLMOutput,
        caption: ImageMetadataDraft | None = None,
    ) -> None:
        self.output = output
        self.caption = caption or ImageMetadataDraft(
            title="Human Ear Anatomy Diagram",
            keywords=["human ear", "pinna", "eardrum", "ossicles", "cochlea", "auditory nerve"],
            description=(
                "Cross-section diagram showing the outer ear pinna, middle ear eardrum and "
                "ossicles, and inner ear cochlea connected to the auditory nerve."
            ),
        )
        self._lock = threading.Lock()
        self.qa_calls: list[tuple[str, str]] = []
        self.caption_calls: list[tuple[int, str]] = []

    def generate_tutor_response(self, *, system_prompt: str, user_prompt: str) -> TutorLLMOutput:
        with self._lock:
            self.qa_calls.append((system_prompt, user_prompt))
        return self.output

    def caption_image(self, image_bytes: bytes, page_text: str) -> ImageMetadataDraft:
        with self._lock:
            self.caption_calls.append((len(image_bytes), page_text))
        return self.caption

    def caption_images_batch(
        self, items: list[CaptionBatchInput]
    ) -> list[BatchImageCaptionItem]:
        results: list[BatchImageCaptionItem] = []
        for item in items:
            draft = self.caption_image(item.image_bytes, item.page_text)
            results.append(
                BatchImageCaptionItem(
                    crop_id=item.crop_id,
                    is_educational_diagram=draft.is_educational_diagram,
                    title=draft.title,
                    keywords=draft.keywords,
                    description=draft.description,
                )
            )
        return results


def test_pdf_parser_cleans_headers_footers_and_preserves_page_metadata():
    pdf_bytes = _build_pdf_with_pymupdf(
        [
            {
                "lines": [
                    "Physics Chapter 12: Sound",
                    "Sound is produced by vibrating objects and travels as longitudinal waves.",
                    "When a tuning fork vibrates, it creates compressions and rarefactions in air.",
                    "Page 1",
                ]
            },
            {
                "lines": [
                    "Physics Chapter 12: Sound",
                    "Wavelength is the distance between two consecutive compressions or crests.",
                    "Amplitude determines the loudness of sound, while frequency determines pitch.",
                    "Page 2",
                ]
            },
            {
                "lines": [
                    "Physics Chapter 12: Sound",
                    "The human ear collects sound via the pinna, vibrates the eardrum, amplifies",
                    "vibrations through the hammer, anvil, and stirrup ossicles, and converts them",
                    "in the cochlea into electrical nerve signals sent along the auditory nerve.",
                    "Page 3",
                ]
            },
        ]
    )
    parsed = extract_and_chunk_pdf(pdf_bytes, chunk_size=180, chunk_overlap=40)

    assert parsed.page_count == 3
    assert parsed.extracted_pages == 3
    assert len(parsed.chunks) >= 3
    assert all("Physics Chapter 12: Sound" not in c.text for c in parsed.chunks)
    assert all("Page 1" not in c.text and "Page 2" not in c.text for c in parsed.chunks)
    assert {c.page for c in parsed.chunks} == {1, 2, 3}
    assert all(c.chunk_id.startswith(f"p{c.page}_c") for c in parsed.chunks)


def test_recursive_chunker_respects_size_and_overlap():
    from app.services.pdf_parser import recursive_chunk_text

    sentences = [
        f"Sentence {i} explains how longitudinal sound waves compress air molecules periodically."
        for i in range(1, 25)
    ]
    chunks = recursive_chunk_text(" ".join(sentences), chunk_size=600, chunk_overlap=100)

    assert len(chunks) >= 3
    assert all(len(c) <= 600 for c in chunks)
    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        tail_words = prev_chunk.split()[-4:]
        assert any(word in next_chunk for word in tail_words)


def test_pdf_parser_rejects_empty_or_scanned_pdf():
    blank_pdf = _build_pdf_with_pymupdf([{"lines": [""]}, {"lines": ["   "]}])
    with pytest.raises(InvalidPdfError):
        extract_and_chunk_pdf(blank_pdf)

    with pytest.raises(InvalidPdfError):
        extract_and_chunk_pdf(b"not a real pdf")


def test_extract_pdf_images_filters_deduplicates_and_caps_by_area(tmp_path: Path):
    tiny_icon = _make_png_bytes(60, 60, (10, 10, 10))
    medium_img = _make_png_bytes(160, 140, (20, 120, 220))
    large_img = _make_png_bytes(300, 200, (30, 180, 90))
    huge_img = _make_png_bytes(400, 300, (210, 80, 40))

    pdf_bytes = _build_pdf_with_pymupdf(
        [
            {"lines": ["Page 1"], "images": [tiny_icon, large_img]},
            {"lines": ["Page 2"], "images": [medium_img, large_img]},
            {"lines": ["Page 3"], "images": [huge_img]},
        ]
    )

    out_dir = tmp_path / "extracted"
    results = extract_pdf_images(pdf_bytes, output_dir=out_dir, max_images=2)

    assert len(results) == 2
    assert [img.page for img in results] == [1, 3]
    for item in results:
        assert item.file_path.is_file()
        assert item.filename.endswith(".png")
        with PILImage.open(item.file_path) as im:
            assert im.width >= 300 and im.height >= 200


def test_end_to_end_dynamic_image_extraction_captioning_and_chat(tmp_path: Path):
    storage_dir = tmp_path / "storage"
    settings = Settings(
        STORAGE_DIR=str(storage_dir),
        GEMINI_API_KEY="",
        TOP_K=4,
        IMAGE_TOP_K=2,
        CHUNK_SIZE=600,
        CHUNK_OVERLAP=100,
        MAX_EXTRACTED_IMAGES=12,
        SIMILARITY_THRESHOLD=0.55,
        IMAGE_SIMILARITY_THRESHOLD=0.58,
    )
    app = create_app(settings=settings)

    ear_diagram = _make_png_bytes(260, 180, (40, 110, 200))
    decorative_icon = _make_png_bytes(50, 50, (200, 200, 200))
    sample_pdf = _build_pdf_with_pymupdf(
        [
            {
                "lines": [
                    "Sound is mechanical energy propagating as longitudinal waves in air.",
                    "Vibrating objects produce alternating compressions and rarefactions.",
                ],
                "images": [decorative_icon],
            },
            {
                "lines": [
                    "The human ear has three parts: outer ear pinna and ear canal, middle ear",
                    "eardrum with ossicle bones (hammer, anvil, stirrup), and inner ear cochlea",
                    "which converts vibrations into electrical signals on the auditory nerve.",
                ],
                "images": [ear_diagram],
            },
        ]
    )

    with TestClient(app) as client:
        # 1. Non-PDF and empty/scanned PDF rejections
        assert (
            client.post("/upload", files={"file": ("notes.txt", b"hello", "text/plain")}).status_code
            == 400
        )
        empty_pdf = _build_pdf_with_pymupdf([{"lines": [""]}])
        assert (
            client.post("/upload", files={"file": ("scan.pdf", empty_pdf, "application/pdf")}).status_code
            == 422
        )

        # 2. Missing GEMINI_API_KEY when PDF has extractable diagram returns 503 cleanly
        no_key_upload = client.post(
            "/upload",
            data={"topicId": "ear_ch12"},
            files={"file": ("ear_ch12.pdf", sample_pdf, "application/pdf")},
        )
        assert no_key_upload.status_code == 503
        assert not (storage_dir / "ear_ch12" / "index.faiss").exists()

        # 3. Inject StubLLMProvider for offline vision captioning + QA
        stub_llm = StubLLMProvider(
            output=TutorLLMOutput(
                answered_from_context=True,
                answer=(
                    "The human ear collects sound via the pinna, vibrates the eardrum and "
                    "ossicles, and sends electrical signals from the cochlea via the auditory nerve."
                ),
                cited_pages=[2],
                selected_image_id="page_2_img_01",
                image_reason="Illustrates the outer, middle, and inner parts of the human ear.",
            )
        )
        app.state.tutor_service = TutorService(
            settings=settings,
            vector_store=app.state.vector_store,
            image_matcher=app.state.image_matcher,
            llm_provider=stub_llm,
        )

        upload_resp = client.post(
            "/upload",
            data={"topicId": "ear_ch12"},
            files={"file": ("ear_ch12.pdf", sample_pdf, "application/pdf")},
        )
        assert upload_resp.status_code == 200
        upload_json = upload_resp.json()
        assert upload_json["topicId"] == "ear_ch12"
        assert upload_json["pageCount"] == 2
        assert upload_json["chunkCount"] >= 2
        assert upload_json["images"] == 1
        assert len(stub_llm.caption_calls) == 1
        assert "cochlea" in stub_llm.caption_calls[0][1]

        topic_dir = storage_dir / "ear_ch12"
        assert (topic_dir / "index.faiss").is_file()
        assert (topic_dir / "chunks.json").is_file()
        assert (topic_dir / "images.json").is_file()
        assert (topic_dir / "images.faiss").is_file()
        assert (topic_dir / "images" / "page_2_img_01.png").is_file()

        # 4. GET /images/{topicId} returns extracted image metadata with /storage URL
        images_resp = client.get("/images/ear_ch12")
        assert images_resp.status_code == 200
        images_data = images_resp.json()
        assert len(images_data["images"]) == 1
        img_entry = images_data["images"][0]
        assert img_entry["filename"] == "page_2_img_01.png"
        assert img_entry["page"] == 2
        assert img_entry["url"] == "/storage/ear_ch12/images/page_2_img_01.png"

        # 5. Serve PNG safely & reject traversal/non-PNG paths
        served_img = client.get("/storage/ear_ch12/images/page_2_img_01.png")
        assert served_img.status_code == 200
        assert served_img.headers["content-type"].startswith("image/png")

        assert client.get("/storage/ear_ch12/images/chunks.json").status_code == 422
        assert client.get("/storage/ear_ch12/images/..bad.png").status_code == 422
        assert client.get("/storage/ear_ch12/images/..%5Cchunks.json").status_code == 422
        assert client.get("/storage/ear_ch12/images/..%2Fchunks.json").status_code in (404, 422)
        assert client.get("/storage/ear_ch12/images/missing.png").status_code == 404

        # 6. Grounded chat selects dynamic diagram
        chat_resp = client.post(
            "/chat",
            json={"topicId": "ear_ch12", "question": "How does the human ear work?"},
        )
        assert chat_resp.status_code == 200
        chat_data = chat_resp.json()
        assert chat_data["refused"] is False
        assert chat_data["citedPages"] == [2]
        assert chat_data["image"] is not None
        assert chat_data["image"]["id"] == "page_2_img_01"
        assert chat_data["image"]["url"] == "/storage/ear_ch12/images/page_2_img_01.png"
        assert len(stub_llm.qa_calls) == 1

        # 7. Refusal gate blocks unrelated questions BEFORE calling LLM
        refusal_resp = client.post(
            "/chat",
            json={
                "topicId": "ear_ch12",
                "question": "How do you bake chocolate chip cookies?",
            },
        )
        assert refusal_resp.status_code == 200
        assert refusal_resp.json()["refused"] is True
        assert refusal_resp.json()["image"] is None
        assert len(stub_llm.qa_calls) == 1

        # 8. /api alias routes work for frontend proxy compatibility
        assert client.get("/api/images/ear_ch12").status_code == 200
        assert client.get("/api/storage/ear_ch12/images/page_2_img_01.png").status_code == 200


def test_text_only_pdf_with_zero_images_works_gracefully(tmp_path: Path):
    storage_dir = tmp_path / "storage"
    settings = Settings(
        STORAGE_DIR=str(storage_dir),
        GEMINI_API_KEY="",
    )
    app = create_app(settings=settings)

    text_only_pdf = _build_pdf_with_pymupdf(
        [
            {
                "lines": [
                    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose",
                    "and oxygen inside plant chloroplasts using chlorophyll pigments.",
                ]
            }
        ]
    )

    with TestClient(app) as client:
        # Even without GEMINI_API_KEY, a 0-image PDF skips vision captioning cleanly.
        upload_resp = client.post(
            "/upload",
            data={"topicId": "bio_ch1"},
            files={"file": ("bio_ch1.pdf", text_only_pdf, "application/pdf")},
        )
        assert upload_resp.status_code == 200
        upload_json = upload_resp.json()
        assert upload_json["images"] == 0

        topic_dir = storage_dir / "bio_ch1"
        assert (topic_dir / "images.json").is_file()
        assert json.loads((topic_dir / "images.json").read_text(encoding="utf-8")) == []
        assert not (topic_dir / "images.faiss").exists()

        images_resp = client.get("/images/bio_ch1")
        assert images_resp.status_code == 200
        assert images_resp.json() == {"topicId": "bio_ch1", "images": []}

        # Chat still works seamlessly with 0 images indexed.
        app.state.tutor_service = TutorService(
            settings=settings,
            vector_store=app.state.vector_store,
            image_matcher=app.state.image_matcher,
            llm_provider=StubLLMProvider(
                output=TutorLLMOutput(
                    answered_from_context=True,
                    answer="Photosynthesis uses sunlight, water, and carbon dioxide in chloroplasts to make glucose and oxygen.",
                    cited_pages=[1],
                    selected_image_id=None,
                )
            ),
        )
        chat_resp = client.post(
            "/chat",
            json={"topicId": "bio_ch1", "question": "What does photosynthesis produce?"},
        )
        assert chat_resp.status_code == 200
        chat_data = chat_resp.json()
        assert chat_data["refused"] is False
        assert chat_data["image"] is None
        assert chat_data["citedPages"] == [1]


def test_extract_vector_diagrams_and_figure_captions(tmp_path: Path):
    """Vector drawings and Figure-captioned regions are rendered once without duplicates."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)

    # Decorative outer page border (should NOT collapse page into one huge image).
    page.draw_rect(pymupdf.Rect(10, 10, 602, 782), color=(0.7, 0.7, 0.7), width=0.5)

    # Tiny decorative square (30x30 pt -> ~62x62 px at 150 DPI -> filtered out <120px).
    page.draw_rect(pymupdf.Rect(50, 50, 80, 80), color=(0.5, 0.5, 0.5), width=1)

    # Real vector diagram (axes + wave + circle) with a Figure caption below it.
    page.draw_line(pymupdf.Point(70, 260), pymupdf.Point(340, 260), width=1.5)
    page.draw_line(pymupdf.Point(70, 140), pymupdf.Point(70, 280), width=1.5)
    page.draw_circle(pymupdf.Point(200, 200), 45, color=(0, 0.4, 0.9), width=2)
    page.insert_text((155, 298), "Fig. 1: Vector Wave Diagram", fontsize=11)

    # Second standalone vector diagram lower on the page (no caption).
    page.draw_rect(pymupdf.Rect(80, 420, 260, 560), color=(0.1, 0.6, 0.2), width=2)
    page.draw_line(pymupdf.Point(80, 420), pymupdf.Point(260, 560), width=2)

    pdf_bytes = doc.tobytes()
    doc.close()

    out_dir = tmp_path / "vec_images"
    extracted = extract_pdf_images(pdf_bytes, output_dir=out_dir)

    assert len(extracted) == 2
    for img in extracted:
        assert img.file_path.is_file()
        with PILImage.open(img.file_path) as im:
            assert im.width >= 120 and im.height >= 120
            # Verify neither image is the full-page border.
            assert im.height < 1200


def test_config_defaults_and_missing_image_non_refusal_prompt(tmp_path: Path):
    defaults = Settings(_env_file=None)
    assert defaults.gemini_model == "gemini-3.5-flash-lite"
    assert defaults.image_similarity_threshold == 0.40
    assert defaults.image_top_k == 4
    assert defaults.max_extracted_images == 40
    assert defaults.caption_batch_size == 5

    storage_dir = tmp_path / "storage"
    settings = Settings(_env_file=None, STORAGE_DIR=str(storage_dir), GEMINI_API_KEY="")
    app = create_app(settings=settings)

    text_only_pdf = _build_pdf_with_pymupdf(
        [
            {
                "lines": [
                    "Sound travels as longitudinal compression and rarefaction waves through air.",
                    "A vibrating tuning fork sets neighboring air particles into oscillation.",
                ]
            }
        ]
    )

    with TestClient(app) as client:
        assert (
            client.post(
                "/upload",
                data={"topicId": "sound_txt"},
                files={"file": ("sound_txt.pdf", text_only_pdf, "application/pdf")},
            ).status_code
            == 200
        )

        stub = StubLLMProvider(
            output=TutorLLMOutput(
                answered_from_context=True,
                answer=(
                    "Sound travels as longitudinal waves of alternating compressions and "
                    "rarefactions produced by vibrating objects. No matching diagram was available in the PDF."
                ),
                cited_pages=[1],
                selected_image_id=None,
            )
        )
        app.state.tutor_service = TutorService(
            settings=settings,
            vector_store=app.state.vector_store,
            image_matcher=app.state.image_matcher,
            llm_provider=stub,
        )

        resp = client.post(
            "/chat",
            json={
                "topicId": "sound_txt",
                "question": "Explain how sound travels through air with an image.",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["refused"] is False
        assert data["image"] is None
        assert data["citedPages"] == [1]
        assert len(stub.qa_calls) == 1
        assert "NEVER refuse the question just because a diagram or image is missing" in stub.qa_calls[0][0]


def test_non_educational_images_are_discarded_and_caption_fallback_crops(tmp_path: Path):
    """Non-educational crops (QR/logo) are discarded; Fig. 11.5 caption captures mixed diagram."""
    storage_dir = tmp_path / "storage"
    settings = Settings(_env_file=None, STORAGE_DIR=str(storage_dir), GEMINI_API_KEY="")
    app = create_app(settings=settings)

    # Page 1: QR-code-like raster (discarded by vision classifier).
    # Page 2: Prose block above + short label-only diagram + "Fig. 11.5: Tuning fork setup" (kept).
    qr_placeholder = _make_png_bytes(180, 180, (15, 15, 15))
    doc = pymupdf.open()

    p1 = doc.new_page(width=612, height=792)
    p1.insert_text((50, 60), "Chapter 11: Sound. Vibrations produce longitudinal waves in air.", fontsize=11)
    p1.insert_image(pymupdf.Rect(420, 80, 560, 220), stream=qr_placeholder)

    p2 = doc.new_page(width=612, height=792)
    p2.insert_text(
        (50, 70),
        "A tuning fork vibrates to create compressions and rarefactions in the surrounding air.",
        fontsize=11,
    )
    # Diagram composed of small isolated labels/bars without a large cluster, above Fig. 11.5.
    p2.insert_text((180, 180), "Tuning fork", fontsize=11)
    p2.insert_text((310, 180), "Air waves", fontsize=11)
    p2.insert_text((190, 240), "Fig. 11.5: Sound wave demonstration", fontsize=11)

    pdf_bytes = doc.tobytes()
    doc.close()

    class SelectiveCaptionStub(StubLLMProvider):
        def caption_image(self, image_bytes: bytes, page_text: str) -> ImageMetadataDraft:
            with self._lock:
                self.caption_calls.append((len(image_bytes), page_text))
            if "Chapter 11: Sound" in page_text and "tuning fork vibrates" not in page_text.lower():
                return ImageMetadataDraft(
                    is_educational_diagram=False,
                    title="Chapter QR Code",
                    keywords=["qr code"],
                    description="Publisher QR code on chapter opening page.",
                )
            return ImageMetadataDraft(
                is_educational_diagram=True,
                title="Tuning Fork Sound Wave Demonstration",
                keywords=["tuning fork", "air waves", "compression", "Fig. 11.5"],
                description="Illustration of a vibrating tuning fork generating sound waves in air.",
            )

    with TestClient(app) as client:
        stub = SelectiveCaptionStub(
            output=TutorLLMOutput(
                answered_from_context=True,
                answer="A tuning fork creates compressions and rarefactions in air.",
                cited_pages=[2],
                selected_image_id="page_2_img_01",
            )
        )
        app.state.tutor_service = TutorService(
            settings=settings,
            vector_store=app.state.vector_store,
            image_matcher=app.state.image_matcher,
            llm_provider=stub,
        )

        upload_resp = client.post(
            "/upload",
            data={"topicId": "ncert_sound"},
            files={"file": ("ncert_sound.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload_resp.status_code == 200
        assert upload_resp.json()["images"] == 1

        topic_dir = storage_dir / "ncert_sound"
        # QR code from page 1 must be deleted and excluded from images.json.
        assert not (topic_dir / "images" / "page_1_img_01.png").exists()
        assert (topic_dir / "images" / "page_2_img_01.png").is_file()

        saved_meta = json.loads((topic_dir / "images.json").read_text(encoding="utf-8"))
        assert len(saved_meta) == 1
        assert saved_meta[0]["page"] == 2
        assert saved_meta[0]["title"] == "Tuning Fork Sound Wave Demonstration"

        images_resp = client.get("/images/ncert_sound")
        assert images_resp.status_code == 200
        assert len(images_resp.json()["images"]) == 1


def test_watermark_exclusion_and_caption_failure_falls_back_gracefully(tmp_path: Path):
    """Multi-page watermark rasters/frames are ignored, and caption failures fall back to text."""
    from app.services.tutor_service import TutorGenerationError

    storage_dir = tmp_path / "storage"
    settings = Settings(_env_file=None, STORAGE_DIR=str(storage_dir), GEMINI_API_KEY="")
    app = create_app(settings=settings)

    page_bodies = [
        "Sound waves originate from vibrating objects such as tuning forks and strings.",
        "Sound propagates as longitudinal pressure disturbances with compressions and rarefactions.",
        "The human ear converts pressure variations into electrical signals for the brain.",
    ]
    watermark_png = _make_png_bytes(400, 400, (220, 220, 220))
    doc = pymupdf.open()
    for page_idx, body_line in enumerate(page_bodies):
        p = doc.new_page(width=612, height=792)
        # Same large watermark raster + background vector frame repeated across all 3 pages.
        p.insert_image(pymupdf.Rect(60, 180, 520, 620), stream=watermark_png)
        p.draw_rect(pymupdf.Rect(60, 180, 520, 620), color=(0.8, 0.8, 0.8), width=1)
        p.insert_text((50, 70), body_line, fontsize=11)
        if page_idx == 1:
            p.draw_circle(pymupdf.Point(200, 320), 40, color=(0, 0.4, 0.9), width=2)
            p.insert_text((130, 385), "Fig. 11.6: Pressure wave graph", fontsize=11)

    pdf_bytes = doc.tobytes()
    doc.close()

    class FailingCaptionStub(StubLLMProvider):
        def caption_image(self, image_bytes: bytes, page_text: str) -> ImageMetadataDraft:
            raise TutorGenerationError("429 RESOURCE_EXHAUSTED")

    with TestClient(app) as client:
        stub = FailingCaptionStub(
            output=TutorLLMOutput(
                answered_from_context=True,
                answer="Sound propagates as pressure variations shown in Fig. 11.6.",
                cited_pages=[2],
                selected_image_id="page_2_img_01",
            )
        )
        app.state.tutor_service = TutorService(
            settings=settings,
            vector_store=app.state.vector_store,
            image_matcher=app.state.image_matcher,
            llm_provider=stub,
        )

        upload_resp = client.post(
            "/upload",
            data={"topicId": "watermark_test"},
            files={"file": ("watermark_test.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload_resp.status_code == 200
        # Watermark across 3 pages was ignored; only page 2's Fig. 11.6 survived fallback!
        assert upload_resp.json()["images"] == 1

        images_resp = client.get("/images/watermark_test")
        assert images_resp.status_code == 200
        imgs = images_resp.json()["images"]
        assert len(imgs) == 1
        assert imgs[0]["page"] == 2
        assert "Fig. 11.6" in imgs[0]["title"]


def test_batched_captioning_crop_id_mapping_and_omission_fallback(tmp_path: Path):
    """caption_images_batch batches by CAPTION_BATCH_SIZE and falls back on omitted crop_id."""
    storage_dir = tmp_path / "storage"
    settings = Settings(
        _env_file=None,
        STORAGE_DIR=str(storage_dir),
        GEMINI_API_KEY="",
        CAPTION_BATCH_SIZE=2,
        MAX_EXTRACTED_IMAGES=40,
    )
    app = create_app(settings=settings)

    tissue_names = [
        ("Parenchyma", "thin-walled living storage cells"),
        ("Collenchyma", "flexible mechanical support corners"),
        ("Sclerenchyma", "lignified dead structural fibers"),
        ("Xylem", "water-conducting tracheids and vessels"),
        ("Phloem", "sieve tubes transporting sugars"),
    ]
    pages = []
    for i, (tname, tdesc) in enumerate(tissue_names, start=1):
        pages.append(
            {
                "lines": [
                    f"{tname} tissue consists of {tdesc} found in vascular plants.",
                    f"Fig. 3.{i}: {tname} structure and cellular cross-section",
                ],
                "images": [_make_png_bytes(220 + i * 10, 180 + i * 5, (35 * i, 40, 230 - 35 * i))],
            }
        )
    pdf_bytes = _build_pdf_with_pymupdf(pages)

    class BatchTrackingStub(StubLLMProvider):
        def __init__(self) -> None:
            super().__init__(
                output=TutorLLMOutput(
                    answered_from_context=True,
                    answer="Tissues perform specialized functions.",
                    cited_pages=[1],
                )
            )
            self.batches: list[list[str]] = []

        def caption_images_batch(
            self, items: list[CaptionBatchInput]
        ) -> list[BatchImageCaptionItem]:
            self.batches.append([item.crop_id for item in items])
            results: list[BatchImageCaptionItem] = []
            for item in items:
                # Deliberately omit page_3_img_01 to verify fallback handling.
                if item.crop_id == "page_3_img_01":
                    continue
                results.append(
                    BatchImageCaptionItem(
                        crop_id=item.crop_id,
                        is_educational_diagram=True,
                        title=f"Captioned {item.crop_id}",
                        keywords=["tissue", item.crop_id],
                        description=f"Batch caption for {item.crop_id} on page {item.page}.",
                    )
                )
            return results

    with TestClient(app) as client:
        stub = BatchTrackingStub()
        app.state.tutor_service = TutorService(
            settings=settings,
            vector_store=app.state.vector_store,
            image_matcher=app.state.image_matcher,
            llm_provider=stub,
        )

        resp = client.post(
            "/upload",
            data={"topicId": "batch_tissues"},
            files={"file": ("batch_tissues.pdf", pdf_bytes, "application/pdf")},
        )
        assert resp.status_code == 200
        assert resp.json()["images"] == 5
        # 5 images with CAPTION_BATCH_SIZE=2 -> 3 batch calls: [2, 2, 1].
        assert [len(b) for b in stub.batches] == [2, 2, 1]

        saved_imgs = client.get("/images/batch_tissues").json()["images"]
        assert len(saved_imgs) == 5
        by_id = {img["id"]: img for img in saved_imgs}
        assert by_id["page_1_img_01"]["title"] == "Captioned page_1_img_01"
        assert "Fig. 3.3" in by_id["page_3_img_01"]["title"]


def test_single_page_callout_box_does_not_create_whole_page_crop(tmp_path: Path):
    """Tinted callout banners & large activity boxes on a single page don't swallow diagrams."""
    doc = pymupdf.open()
    page = doc.new_page(width=594, height=785)

    # Single-page tinted callout header + large brown activity box border covering upper page.
    page.draw_rect(
        pymupdf.Rect(68, 178, 491, 202),
        color=None,
        fill=(0.95, 0.90, 0.85),
    )
    page.draw_rect(
        pymupdf.Rect(68, 178, 491, 464),
        color=(0.63, 0.33, 0.04),
        fill=None,
        width=1.5,
    )
    page.insert_text(
        (80, 220),
        "Activity: Observe the structural differences between epithelial cell layers in the table.",
        fontsize=11,
    )

    # Genuine diagram below the callout box with a Fig. 3.11 caption.
    diagram_png = _make_png_bytes(240, 180, (50, 140, 190))
    page.insert_image(pymupdf.Rect(310, 485, 520, 645), stream=diagram_png)
    page.insert_text((340, 665), "Fig. 3.11: Epithelial tissues", fontsize=11)

    pdf_bytes = doc.tobytes()
    doc.close()

    extracted = extract_pdf_images(pdf_bytes, output_dir=tmp_path / "callout_out", max_images=40)
    assert len(extracted) == 1
    with PILImage.open(extracted[0].file_path) as im:
        page_px_area = (594 * 150 / 72) * (785 * 150 / 72)
        crop_ratio = (im.width * im.height) / page_px_area
        assert crop_ratio < 0.25
