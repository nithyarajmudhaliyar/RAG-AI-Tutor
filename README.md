# RAG-Based AI Tutor Chatbot with Automatic Image Retrieval (`AITutor`)

A full-stack Retrieval-Augmented Generation (RAG) study tutor built with **FastAPI**, **pdfplumber**, **PyMuPDF**, **sentence-transformers** (`BAAI/bge-small-en-v1.5`), **FAISS**, **Google Gemini (`gemini-3.5-flash-lite`)**, and **React + Vite**.

---

## 1. Overview & Key Features

Students can upload **any text-based PDF** (science, biology, physics, engineering, history, or lecture notes), ask natural-language questions, and receive explanations grounded strictly in their uploaded pages alongside inline diagrams extracted directly from that PDF.

### Key Capabilities

- **Arbitrary PDF Ingestion & Hygiene:** Extracts selectable text page-by-page (`pdfplumber`), strips repeating running headers/footers and page numbers, rejects empty/corrupt/scanned PDFs (`HTTP 422`), and chunks pages recursively (`~600` chars with `~100`-char word-aligned overlap).
- **Local Semantic Retrieval:** Generates L2-normalized embeddings locally with `BAAI/bge-small-en-v1.5` (no external embedding daemon needed) and persists per-topic `faiss.IndexFlatIP` indices under `backend/storage/{topicId}/`.
- **Grounded Answers & Deterministic Refusal Gate:** Blocks off-topic hallucinations at two layers—a pre-LLM cosine similarity threshold (`SIMILARITY_THRESHOLD=0.55`) and strict structured Gemini prompts (`TutorLLMOutput`) returning exact cited page numbers and source excerpt scores.
- **Dynamic Multi-Pass Diagram Extraction & Vision Auto-Captioning:** Combines PyMuPDF embedded raster extraction, vector drawing clustering (`cluster_drawings`), and `Fig.`/`Figure` caption-anchored cropping with watermark, callout-box, and prose-density guards; captions crops in batches via `gemini-3.5-flash-lite` Vision (`BatchImageCaptionOutput`) with `is_educational_diagram` filtering and page-text fallback.
- **Studio Frontend with Refresh Persistence:** Responsive two-column React + Vite workspace featuring drag-and-drop PDF upload, a collapsible **Extracted Diagrams** lightbox gallery (`GET /api/images/{topicId}`), click-to-zoom inline answer diagrams, `Clear chat`, and automatic `localStorage` session restore validated against the backend on reload.

### Architecture Flow (`/upload` & `/chat`)

```mermaid
flowchart TB
  UI["React + Vite Frontend (:5173) — localStorage + /api & /storage proxy"]

  subgraph INGEST["Ingestion Flow: POST /upload"]
    UP["routes.py: upload_pdf()"]
    TXT["pdf_parser.py: extract_and_chunk_pdf() (pdfplumber + recursive_chunk_text)"]
    IMG["pdf_parser.py: extract_pdf_images() (pymupdf raster + vector + Fig. crops)"]
    VS_BUILD["vector_store.py: FaissVectorStore.build_and_save() (BAAI/bge-small-en-v1.5)"]
    CAP["tutor_service.py: caption_images_batch() (Gemini 3.5 Flash Lite Vision, batch=5)"]
    IM_BUILD["image_matcher.py: ImageMatcher.build_and_save() (images.json + images.faiss)"]
  end

  subgraph CHAT["Query Flow: POST /chat"]
    CH["routes.py: chat_with_tutor()"]
    SEARCH["vector_store.py: FaissVectorStore.search() (TOP_K = 4)"]
    GATE{"top_score >= SIMILARITY_THRESHOLD (0.55)?"}
    REFUSE["Return ChatResponse(refused=true, no LLM call)"]
    IM_SEARCH["image_matcher.py: retrieve_candidates() (IMAGE_TOP_K=4, min_score=0.40)"]
    QA["tutor_service.py: generate_tutor_response() (Gemini 3.5 Flash Lite Structured JSON)"]
    RESP["Return ChatResponse (answer, citedPages, citations, selected image)"]
  end

  STORAGE[("backend/storage/{topicId}/ — index.faiss, chunks.json, images.json, images.faiss, images/*.png")]

  UI -->|"POST /api/upload"| UP
  UP --> TXT --> VS_BUILD --> STORAGE
  UP --> IMG --> CAP --> IM_BUILD --> STORAGE

  UI -->|"POST /api/chat"| CH
  CH --> SEARCH --> STORAGE
  SEARCH --> GATE
  GATE -->|"No"| REFUSE
  GATE -->|"Yes"| IM_SEARCH --> STORAGE
  IM_SEARCH --> QA --> RESP
  UI -->|"GET /api/images/{topicId} & /storage/.../*.png"| STORAGE
```

---

## 2. Project Structure

```text
AITutor/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                        # FastAPI app, lifespan service init, CORS, mounts routes at / and /api
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   └── routes.py                  # GET /health, POST /upload, POST /chat, GET /images/{topicId}, GET /storage/...
│   │   ├── core/
│   │   │   ├── __init__.py
│   │   │   └── config.py                  # Pydantic BaseSettings (.env loading, thresholds, batch/chunk limits)
│   │   ├── schemas/
│   │   │   ├── __init__.py
│   │   │   └── models.py                  # Pydantic v2 API models and Gemini structured JSON schemas
│   │   └── services/
│   │       ├── __init__.py
│   │       ├── pdf_parser.py              # pdfplumber text cleaning/chunking + pymupdf dynamic figure extraction
│   │       ├── vector_store.py            # Local EmbeddingService + per-topic FAISS IndexFlatIP text index
│   │       ├── image_matcher.py           # Per-topic images.json/images.faiss + path-validated PNG resolution
│   │       └── tutor_service.py           # LLMProvider wrapper, Gemini 3.5 Flash Lite batch captioning, RAG QA & refusal gate
│   ├── storage/                           # Git-ignored per-topic indices and extracted PNGs
│   ├── tests/
│   │   └── test_api_and_pipeline.py       # 12 unit & FastAPI integration tests (pytest)
│   ├── requirements.txt                   # Python dependencies
│   └── .env.example                       # Environment configuration template
├── frontend/
│   ├── index.html                         # Root HTML template and SVG favicon
│   ├── package.json                       # React 18, Vite 6 scripts & dependencies
│   ├── vite.config.js                     # Dev server (:5173) with /api and /storage proxies to :8000
│   └── src/
│       ├── main.jsx                       # React root mount
│       ├── App.jsx                        # Two-column studio layout, session restore & validation, state orchestration
│       ├── api.js                         # ApiError + fetch wrappers for /upload, /chat, /images/:topicId
│       ├── storage.js                     # Safe localStorage persistence (aitutor_active_topic, aitutor_chat_${topicId})
│       ├── styles.css                     # Responsive studio theme, CSS variables, animations, lightbox styles
│       └── components/
│           ├── PdfUploader.jsx            # Drag-and-drop PDF uploader, Topic ID input, index summary tiles
│           ├── ExtractedDiagramsStrip.jsx # Collapsible Extracted Diagrams (N) gallery + modal lightbox preview
│           ├── ChatWindow.jsx             # Starter prompts, Clear chat control, scrollable feed, question composer
│           └── MessageBubble.jsx          # Grounded badges, cited page chips, expandable excerpts, zoomable diagrams
├── .gitignore
└── README.md
```

---

## 3. Local Setup & Run Steps

### Prerequisites

- **Python 3.11+** (verified on Python 3.12)
- **Node.js 18+** and **npm**
- A **Google Gemini API key** (`GEMINI_API_KEY`) for Gemini Vision diagram captioning and grounded tutor chat

### Step 1: Clone & Configure the Backend

```bash
git clone <your-repo-url>
cd AITutor/backend

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit backend/.env and set GEMINI_API_KEY=<your-gemini-api-key>
```

> **Note:** First startup or first PDF upload/query downloads `BAAI/bge-small-en-v1.5` locally via `sentence-transformers` and caches it in your Hugging Face cache directory.

Start the FastAPI backend from `AITutor/backend/`:

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

### Step 2: Configure & Run the Frontend

In a second terminal from `AITutor/frontend/`:

```bash
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api/*` (rewritten to `/*`) and `/storage/*` directly to `http://127.0.0.1:8000`.

### Step 3: Run Tests & Production Build

Run the offline backend test suite from `AITutor/`:

```bash
backend/.venv/bin/pytest backend/tests -v
```

_(The test suite uses synthetic PDFs generated in-memory and deterministic stub `LLMProvider` implementations, so all 12 tests run offline without needing a live Gemini API key.)_

Build the frontend production bundle from `AITutor/frontend/`:

```bash
npm run build
```

### Configuration Reference (`backend/app/core/config.py` & `.env.example`)

`Settings` (`pydantic_settings.BaseSettings`) reads variables from `backend/.env` (`extra="ignore"`):

| Variable                     | Default                                       | Validation / Constraint                | Purpose                                                                                   |
| ---------------------------- | --------------------------------------------- | -------------------------------------- | ----------------------------------------------------------------------------------------- |
| `GEMINI_API_KEY`             | `""`                                          | Required for live Gemini calls         | Google Gemini API key                                                                     |
| `GEMINI_MODEL`               | `gemini-3.5-flash-lite`                       | String                                 | Gemini model used for both QA and batched Vision captioning                               |
| `LLM_TIMEOUT_SECONDS`        | `30.0`                                        | Float (converted to ms)                | HTTP timeout for `google.genai.Client` requests                                           |
| `EMBEDDING_MODEL`            | `BAAI/bge-small-en-v1.5`                      | String                                 | Local `sentence-transformers` model for text & diagram embeddings                         |
| `TOP_K`                      | `4`                                           | `1..20`                                | Number of text chunks retrieved per question                                              |
| `IMAGE_TOP_K`                | `4`                                           | `1..10`                                | Max diagram candidates supplied to Gemini QA                                              |
| `CHUNK_SIZE`                 | `600`                                         | `150..2000`                            | Target maximum character length per text chunk                                            |
| `CHUNK_OVERLAP`              | `100`                                         | `0..500`                               | Word-aligned character overlap between consecutive chunks on a page                       |
| `MAX_EXTRACTED_IMAGES`       | `40`                                          | `1..100`                               | Maximum PNG diagrams retained per uploaded PDF                                            |
| `CAPTION_BATCH_SIZE`         | `5`                                           | `1..10`                                | Maximum image crops sent in a single multimodal Vision call                               |
| `MIN_EXTRACTED_CHARS`        | `50`                                          | `>= 10`                                | Minimum non-whitespace characters required before rejecting as scanned/empty (`HTTP 422`) |
| `MAX_UPLOAD_MB`              | `25`                                          | `1..100`                               | Maximum uploaded PDF size (`HTTP 413` if exceeded)                                        |
| `SIMILARITY_THRESHOLD`       | `0.55`                                        | `0.0..1.0`                             | Minimum top-chunk cosine similarity before deterministic pre-LLM refusal                  |
| `IMAGE_SIMILARITY_THRESHOLD` | `0.40`                                        | `0.0..1.0`                             | Minimum cosine similarity for retrieved diagram candidates                                |
| `STORAGE_DIR`                | `storage`                                     | Relative to `backend/` unless absolute | Root directory holding per-topic FAISS indices and PNGs                                   |
| `ALLOWED_ORIGINS`            | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated or JSON array          | CORS allowed frontend origins                                                             |

---

## 4. RAG Pipeline Explanation

1. **Page-by-Page Text Extraction & Cleaning (`extract_and_chunk_pdf` in `backend/app/services/pdf_parser.py`):**
   - Opens uploaded bytes with `pdfplumber.open(io.BytesIO(pdf_bytes))` using `extract_text(x_tolerance=2, y_tolerance=3)`.
   - On documents with 3+ non-empty pages, `_detect_running_edge_patterns` inspects the top 2 and bottom 2 lines (`<= 120` chars), normalizes digits to `#`, and marks patterns occurring on `>= 40%` of pages (at least 2 pages) as running headers/footers.
   - `_clean_page_lines` strips detected running headers/footers, standalone page-number patterns (`12`, `Page 3 of 10`, `- 4 -`), extra spaces, and excessive blank lines.
   - If the PDF is corrupt, encrypted, empty, or extracts fewer than `MIN_EXTRACTED_CHARS` (`50`) non-whitespace characters (typical of scanned image-only PDFs), `InvalidPdfError` raises **HTTP 422**.

2. **Recursive Metadata-Preserving Chunking (`recursive_chunk_text`):**
   - Splits each cleaned page independently (chunks never bleed across page boundaries) along separators `["\n\n", "\n", "__SENTENCE__", "; ", ", ", " "]`, packing atomic units up to `CHUNK_SIZE=600` characters.
   - Carries `CHUNK_OVERLAP=100` trailing characters trimmed cleanly to word boundaries (`_extract_word_aligned_overlap`) into the next chunk on the same page.
   - Produces deterministic `ChunkRecord` entries with `chunk_id` (`p{page}_c{idx:03d}`), `page` (1-based), and `text`.

3. **Local Embeddings & Per-Topic FAISS Persistence (`backend/app/services/vector_store.py`):**
   - `EmbeddingService` loads `SentenceTransformer("BAAI/bge-small-en-v1.5")` via `@lru_cache(maxsize=4)` and encodes strings with `normalize_embeddings=True`, `np.ascontiguousarray(..., dtype=np.float32)`, and `faiss.normalize_L2(array)`. Because vectors are L2-normalized, `faiss.IndexFlatIP` inner product equals cosine similarity.
   - `FaissVectorStore.build_and_save` validates `topicId` (`^[a-zA-Z0-9_-]{1,64}$`, or derives one via `slugify_topic_id`) and persists `backend/storage/{topicId}/index.faiss` and `chunks.json`.

4. **Retrieval & Two-Layer Refusal Gate (`TutorService.answer_question` in `backend/app/services/tutor_service.py`):**
   - Queries `index.faiss` for `TOP_K=4` chunks sorted by descending similarity score.
   - **Pre-LLM Deterministic Gate:** If no chunks exist or `top_score < SIMILARITY_THRESHOLD` (`0.55`), returns `ChatResponse(refused=True, citedPages=[], citations=[], image=None, topScore=...)` immediately without calling Gemini.
   - **LLM-Level Grounding:** When chunks pass the gate, Gemini receives only the retrieved `[Excerpt idx | Page ... | Chunk ... | Score ...]` blocks plus eligible diagram candidates via `_build_prompt`, enforced under `TutorLLMOutput` JSON schema. If `answered_from_context` is `False`, the tutor returns a grounded refusal; otherwise `cited_pages` is sanitized strictly against `available_pages` from the retrieved chunks.

---

## 5. Image Extraction & Retrieval Logic

No hardcoded diagram manifest or fixed chapter dataset is used—diagrams are discovered, filtered, captioned, and indexed automatically for **any uploaded PDF**.

### A. Multi-Pass `pymupdf` Extraction (`extract_pdf_images` in `pdf_parser.py`)

1. **Pass 1 — Raster & Watermark Inventory:**
   - Iterates embedded images (`page.get_images(full=True)`) once per `xref`, converting masks/colorspaces cleanly to PNG.
   - Tracks rasters down to `20px` so multi-panel sub-figures can be grouped into composite diagrams later, while marking `width >= 120` and `height >= 120` (`min_dimension=120`) for standalone eligibility.
   - Rejects uniform/blank canvases (`np.std < 4.0`) and full-page frames (`_is_full_page_frame`: `>= 85%` of page width & height).
   - Computes SHA-256 hashes across pages (`watermark_hashes`) to drop repeated watermarks/headers (`>= 3` pages across `3+` page docs, or `>= 2` large `>= 25%` page-area hits across `2+` page docs).
2. **Pass 2 — Page Text Roles, Vector Clustering & Container Filtering:**
   - `_extract_page_text_roles` uses `page.get_text("dict")` to separate body `prose_blocks`, `Fig.`/`Figure` `caption_rects` (merging overprinted faux-bold caption duplicates), and short inline diagram `label_rects`.
   - Before clustering vector strokes with `page.cluster_drawings(drawings=filtered_drawings, x_tolerance=12, y_tolerance=12)`, `_is_container_or_background_drawing` removes page borders/backgrounds (`>= 65%` width & `>= 50%` height), wide tinted banner headers (`fill != None`, `>= 45%` width, height `>= 16pt`), wide unfilled callout/Activity boxes (`>= 45%` width, `>= 10%` page height), and wide horizontal rules (`>= 65%` width, height `<= 4pt`).
   - Also drops decorative prose-overlay rasters covering `>= 30%` of page area with `>= 50` enclosed prose words.
3. **Caption-Anchored Cropping & Whole-Page Crop Guards:**
   - Establishes column-aware horizontal search windows (splitting side-by-side captions at midpoints) and vertical ceilings above each `Fig.`/`Figure` caption (capped at `35%` of page height and bounded by intervening prose blocks or prior captions).
   - Assigns each visual cluster or raster sub-panel exclusively to its nearest compatible caption, tightly bounding visuals + nearby inline labels + the caption, and renders the region at **150 DPI** (`page.get_pixmap(clip=rect, dpi=150)`).
   - Discards oversized or paragraph-heavy crops (`area_ratio > 0.60` or `>= 45` prose words for captioned crops; `> 0.50` or `>= 25` prose words for standalone vector clusters).
   - Deduplicates overlapping bounding boxes (preferring tighter captioned crops) and SHA-256 PNG hashes, prioritizes captioned figures followed by largest pixel area up to `MAX_EXTRACTED_IMAGES=40`, and writes `page_{page_num}_img_{seq:02d}.png` to `backend/storage/{topicId}/images/`.

### B. Batched Gemini Vision Auto-Captioning & Filtering (`TutorService.index_topic_images`)

- Groups extracted PNGs into batches of `CAPTION_BATCH_SIZE=5` (`CaptionBatchInput` with `crop_id`, `page`, `image_bytes`, and raw `page_text`).
- `GeminiLLMProvider.caption_images_batch` interleaves `_summarize_page_context` (prioritizing `Fig.`/`Figure` lines) and `types.Part.from_bytes(..., mime_type="image/png")` in one structured multimodal request returning `BatchImageCaptionOutput` items keyed by `crop_id`.
- Calls use `_call_with_retry` (`max_retries=3`, exponential backoff `1.5s`, `3.0s` on `429`, `resource_exhausted`, `rate limit`, `quota`, `503`, `unavailable`, or `timeout`).
- Any crop flagged `is_educational_diagram=false` (QR codes, barcodes, bare copyright/ISBN text, publisher logos, blank/corrupted crops) has its PNG unlinked from disk and is excluded.
- If a batch fails after retries (`TutorGenerationError`) or omits a `crop_id`, `_build_fallback_image_metadata` builds searchable metadata from the `Fig.` caption and surrounding page text so valid extracted diagrams are preserved (missing `GEMINI_API_KEY` raises `TutorConfigurationError` -> HTTP 503 when extracted images need captioning).
- `ImageMatcher.build_and_save` persists `images.json` and indexes `"{title}. Keywords: {keywords}. {description}"` into `backend/storage/{topicId}/images.faiss` (`IndexFlatIP`), skipping `images.faiss` cleanly if zero valid diagrams remain.

### C. Two-Stage Diagram Selection on `/chat`

1. `ImageMatcher.retrieve_candidates` embeds the student question using `BAAI/bge-small-en-v1.5` and returns up to `IMAGE_TOP_K=4` candidates from `images.faiss` scoring at or above `IMAGE_SIMILARITY_THRESHOLD=0.40`.
2. Gemini receives those candidates in `_build_prompt` and sets `selected_image_id` (plus `image_reason`) or `null` in `TutorLLMOutput`. The backend verifies that `selected_image_id` exists in the retrieved candidate set before attaching `SelectedImage` (`/storage/{topicId}/images/{filename}`) to `ChatResponse`.

---

## 6. Prompts Used (Verbatim)

Both system prompts below are copied verbatim from `backend/app/services/tutor_service.py` and paired with Gemini JSON schema enforcement (`TutorLLMOutput` and `BatchImageCaptionOutput`). Both calls retain `temperature=0.2` for swappable-model compatibility behind `LLMProvider`, while `gemini-3.5-flash-lite` relies on closed-book prompting, Pydantic response schemas, and its default minimal thinking budget for fast, consistent structured output.

### 6.1 Grounded Tutor QA System Prompt (`_SYSTEM_PROMPT`)

```text
You are a patient, accurate AI science and study tutor.
Your rules are strict:
1. Answer ONLY using the provided PDF excerpts. Do NOT rely on outside knowledge or invent facts.
2. NEVER refuse the question just because a diagram or image is missing or no candidate diagram matches. If the user asks to explain a concept "with an image" or asks for a diagram that is not among the Candidate Diagrams (or none are available), you MUST still explain the concept thoroughly using the retrieved PDF text excerpts, set "answered_from_context" to true, and set "selected_image_id" and "image_reason" to null (you may briefly note that no matching diagram was available in the excerpts).
3. Set "answered_from_context" to false (triggering a refusal) ONLY when the retrieved PDF text excerpts themselves do not contain enough information to answer the concept or question; in that case, politely state what is missing in "answer", set "cited_pages" to [], and set "selected_image_id" and "image_reason" to null.
4. When answering from the excerpts, list only the exact page numbers from the excerpts that support your answer in "cited_pages".
5. If candidate diagrams are provided and one of them directly illustrates the concept you are explaining, set "selected_image_id" to that diagram's exact id and provide a brief one-sentence "image_reason". Otherwise set both to null. Never invent an image id.
```

**Why each rule exists:**

- **Rule 1 (Closed-book constraint):** Prevents the model from hallucinating external textbook trivia when a student asks about specifics from their uploaded PDF.
- **Rule 2 (Graceful missing-image handling):** Prevents false refusals when a student writes _"explain X with a diagram"_—if text excerpts cover _X_, the tutor answers thoroughly and sets `selected_image_id` to `null`.
- **Rule 3 (Text-driven refusal alignment):** Works alongside the `SIMILARITY_THRESHOLD` gate to refuse only when retrieved PDF text truly lacks coverage, clearing `cited_pages` and images cleanly.
- **Rule 4 (Verifiable citations):** Keeps `cited_pages` anchored to exact retrieved page numbers (further cross-checked in Python against `available_pages`).
- **Rule 5 (Strict diagram grounding):** Ensures Gemini selects only an actual candidate ID from `ImageMatcher` or `null`, preventing fabricated filenames or irrelevant image attachments.

### 6.2 Batched Vision Auto-Captioning System Prompt (`_CAPTION_SYSTEM_PROMPT`)

```text
You generate educational metadata and filter obvious non-content for batches of image crops extracted from study PDFs.
For EACH provided crop_id, examine the image together with its page text/captions and return an entry with:
- crop_id: exact crop_id string provided before the image
- is_educational_diagram: set to false ONLY for obvious non-educational artifacts: QR codes, barcodes, bare copyright/ISBN text, standalone publisher/school logos, or completely blank/corrupted boxes. Set to true for ALL textbook figures, sketches, photos, charts, schematics, and diagrams (even if they contain labels or nearby caption/prose text).
- title: short, clear diagram title (5-12 words)
- keywords: 3 to 8 important terms, labels, or concepts visible or directly depicted
- description: 1 to 3 factual sentences explaining what the diagram illustrates.
```

**Why each rule exists:**

- **`crop_id` echoing:** Allows multiple PNGs (`CAPTION_BATCH_SIZE=5`) to be captioned in a single multimodal call while safely mapping structured outputs back to exact files (with per-item text fallback if an ID is omitted).
- **Conservative `is_educational_diagram` rejection:** Filters publisher QR codes, logos, and blank boxes without accidentally discarding genuine science figures that contain text labels or captured captions.
- **Search-oriented `title` + `keywords` + `description`:** Creates rich semantic text (`"{title}. Keywords: {keywords}. {description}"`) so vector search in `images.faiss` matches student conceptual queries even when PDF captions are terse.

---

## 7. API Reference

All routes are mounted both at root (`/`) and under `/api` (`include_in_schema=False`) in `backend/app/main.py` so direct backend calls and Vite `/api` proxy calls share the exact same contract.

| Method & Path                              | Purpose                                                                        | Status Codes                             |
| ------------------------------------------ | ------------------------------------------------------------------------------ | ---------------------------------------- |
| `GET /health`                              | Backend liveness check                                                         | `200`                                    |
| `POST /upload`                             | Parse `.pdf`, extract & caption diagrams, build `index.faiss` + `images.faiss` | `200`, `400`, `413`, `422`, `502`, `503` |
| `POST /chat`                               | Grounded RAG QA with refusal gate and top diagram matching                     | `200`, `404`, `422`, `502`, `503`        |
| `GET /images/{topicId}`                    | List extracted educational diagram metadata & URLs for a topic                 | `200`, `404`, `422`                      |
| `GET /storage/{topicId}/images/{filename}` | Serve extracted PNG image (path-traversal validated)                           | `200`, `404`, `422`                      |

### `GET /health`

```bash
curl -s http://127.0.0.1:8000/health
```

```json
{ "status": "ok" }
```

### `POST /upload`

- **Form fields:** `file` (`.pdf`, `<= MAX_UPLOAD_MB` MB), optional `topicId` (or `topic_id`; `^[a-zA-Z0-9_-]{1,64}$`, defaults to filename slug via `slugify_topic_id`).
- **Errors:** `400` non-`.pdf` file; `413` exceeds `MAX_UPLOAD_MB` (`25` MB); `422` invalid `topicId` or empty/corrupt/scanned PDF (`< MIN_EXTRACTED_CHARS`); `503` missing/placeholder `GEMINI_API_KEY` when extracted diagrams require Vision captioning; `502` upstream Gemini generation failure.

```bash
curl -s -X POST http://127.0.0.1:8000/upload \
  -F "file=@./Sound.pdf" \
  -F "topicId=sound"
```

```json
{
  "topicId": "sound",
  "filename": "Sound.pdf",
  "pageCount": 14,
  "chunkCount": 99,
  "images": 18,
  "message": "Indexed 99 chunks and 18 diagram(s) across 14 page(s) for topic 'sound'."
}
```

### `POST /chat`

- **JSON body:** `{ "topicId": "<1-64 chars>", "question": "<1-2000 chars>" }`
- **Errors:** `404` topic not found; `422` invalid `topicId`, empty/whitespace question, or Pydantic body validation failure; `503` missing `GEMINI_API_KEY`; `502` upstream Gemini generation failure.

```bash
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"topicId":"sound","question":"How do longitudinal sound waves travel through air?"}'
```

```json
{
  "topicId": "sound",
  "answer": "...",
  "refused": false,
  "citedPages": [3, 4],
  "citations": [
    {
      "chunkId": "p3_c002",
      "page": 3,
      "score": 0.7421,
      "snippet": "..."
    }
  ],
  "image": {
    "id": "page_3_img_01",
    "page": 3,
    "title": "Compression and rarefaction in longitudinal waves",
    "description": "...",
    "url": "/storage/sound/images/page_3_img_01.png",
    "score": 0.6184,
    "reason": "Shows compressions and rarefactions created by a vibrating tuning fork."
  },
  "topScore": 0.7421
}
```

### `GET /images/{topicId}`

- **Errors:** `404` topic not indexed; `422` invalid `topicId`.

```bash
curl -s http://127.0.0.1:8000/images/sound
```

```json
{
  "topicId": "sound",
  "images": [
    {
      "id": "page_3_img_01",
      "filename": "page_3_img_01.png",
      "page": 3,
      "title": "Compression and rarefaction in longitudinal waves",
      "keywords": ["compression", "rarefaction", "tuning fork"],
      "description": "...",
      "url": "/storage/sound/images/page_3_img_01.png",
      "score": null
    }
  ]
}
```

### `GET /storage/{topicId}/images/{filename}`

- **Security & Validation:** Enforces `validate_topic_id` and `validate_image_filename` (`^[a-zA-Z0-9_-]+\.png$`) plus resolved directory containment (`resolve_image_path`). Returns `422` for malformed slugs/filenames and `404` if missing; `.faiss` and `.json` files are never exposed.

```bash
curl -I http://127.0.0.1:8000/storage/sound/images/page_3_img_01.png
```

---

## 8. Known Limitations & Future Improvements

- **Stateless Single-Turn `/chat`:** `ChatRequest` carries only `{ topicId, question }`. The UI persists message history locally across refreshes (`localStorage`), but the backend embeds each question independently without conversational query rewriting (e.g., resolving pronouns like _"explain that diagram more"_ against previous turns).
- **English-Focused Embeddings:** Default `BAAI/bge-small-en-v1.5` targets English study texts. Supporting multilingual PDFs reliably would require configuring a multilingual embedding model in `EMBEDDING_MODEL`.
- **No OCR for Scanned PDFs:** `pdfplumber` relies on embedded PDF text streams; scanned or image-only PDFs are intentionally rejected with HTTP 422 rather than run through an OCR pipeline.
- **Development-Only Vite Proxy:** `frontend/vite.config.js` proxies `/api` and `/storage` to `http://127.0.0.1:8000` only under Vite (`npm run dev` / `vite preview`). Serving the built `frontend/dist/` bundle in production requires reverse-proxy rules (e.g., Nginx/Caddy forwarding `/api/*` and `/storage/*` to Uvicorn) or mounting static build assets directly in FastAPI.
- **Single-Process Local FAISS Persistence & Layout Heuristics:** Per-topic indices are written directly to `backend/storage/{topicId}/` without file locks or atomic temp-directory swaps (suitable for single-worker local usage, not concurrent uploads to the same `topicId`), and diagram cropping relies on geometric/caption heuristics that can still miss uncaptioned diagrams tightly interleaved with prose. Automated tests currently cover backend pipelines (`pytest`); frontend components are verified via `npm run build` and lack browser/Vitest unit tests.

---

## 9. Demo Video

- [Link](https://drive.google.com/file/d/1qneS_h3a8yab_qCjbbbVSvfNRdn-35WU/view?usp=sharing)
