"""PDF text extraction, header/footer cleaning, and recursive chunking service."""

from __future__ import annotations

import hashlib
import io
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pdfplumber
import pymupdf
from PIL import Image as PILImage

from app.schemas.models import ChunkRecord, ExtractedImage


class InvalidPdfError(Exception):
    """Raised when an uploaded PDF is invalid, empty, or scanned without extractable text."""


@dataclass(frozen=True)
class ParsedPdfResult:
    """Result of extracting and chunking a PDF document."""

    page_count: int
    extracted_pages: int
    chunks: list[ChunkRecord]
    page_texts: dict[int, str] = field(default_factory=dict)


_PAGE_NUMBER_LINE_RE = re.compile(
    r"^\s*(?:page\s*)?\d+(?:\s*(?:/|of)\s*\d+)?\s*$"
    r"|^\s*[-–—]\s*\d+\s*[-–—]\s*$",
    re.IGNORECASE,
)
_DIGIT_NORMALIZER_RE = re.compile(r"\d+")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_FIGURE_CAPTION_RE = re.compile(r"^\s*(?:Fig\.?|Figure)\s*\d+", re.IGNORECASE)
_FIGURE_CAPTION_PUNCT_RE = re.compile(
    r"^\s*(?:Fig\.?|Figure)\s*\d+(?:\.\d+)*\s*[:.\-—)]",
    re.IGNORECASE,
)
_SECTION_HEADING_RE = re.compile(
    r"^\s*(?:\d+\.\d+(?:\.\d+)*\s+\S|(?:Activity|Example|Table)\s+\d+)",
    re.IGNORECASE,
)


def _normalize_line_pattern(line: str) -> str:
    """Normalize digits so page-numbered headers/footers match across pages."""
    collapsed = _MULTI_SPACE_RE.sub(" ", line.strip()).lower()
    return _DIGIT_NORMALIZER_RE.sub("#", collapsed)


def _detect_running_edge_patterns(
    pages_lines: list[list[str]],
    edge_window: int = 2,
) -> tuple[set[str], set[str]]:
    """Identify header and footer patterns repeated across multiple pages."""
    non_empty_pages = [lines for lines in pages_lines if lines]
    if len(non_empty_pages) < 3:
        return set(), set()

    min_occurrences = max(2, int(len(non_empty_pages) * 0.4 + 0.999))
    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()

    for lines in non_empty_pages:
        seen_top: set[str] = set()
        for line in lines[:edge_window]:
            stripped = line.strip()
            if 0 < len(stripped) <= 120:
                seen_top.add(_normalize_line_pattern(stripped))
        top_counts.update(seen_top)

        seen_bottom: set[str] = set()
        for line in lines[-edge_window:]:
            stripped = line.strip()
            if 0 < len(stripped) <= 120:
                seen_bottom.add(_normalize_line_pattern(stripped))
        bottom_counts.update(seen_bottom)

    header_patterns = {p for p, count in top_counts.items() if count >= min_occurrences}
    footer_patterns = {p for p, count in bottom_counts.items() if count >= min_occurrences}
    return header_patterns, footer_patterns


def _clean_page_lines(
    lines: list[str],
    header_patterns: set[str],
    footer_patterns: set[str],
    edge_window: int = 2,
) -> str:
    """Strip detected running headers/footers, standalone page numbers, and extra whitespace."""
    if not lines:
        return ""

    start = 0
    end = len(lines)

    while start < min(edge_window, end):
        candidate = lines[start].strip()
        if not candidate or _PAGE_NUMBER_LINE_RE.match(candidate):
            start += 1
            continue
        if len(candidate) <= 120 and _normalize_line_pattern(candidate) in header_patterns:
            start += 1
            continue
        break

    while end > max(start, len(lines) - edge_window):
        candidate = lines[end - 1].strip()
        if not candidate or _PAGE_NUMBER_LINE_RE.match(candidate):
            end -= 1
            continue
        if len(candidate) <= 120 and _normalize_line_pattern(candidate) in footer_patterns:
            end -= 1
            continue
        break

    cleaned_lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in lines[start:end]]
    text = "\n".join(cleaned_lines)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def _split_atomically(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    """Recursively break text along paragraph, line, sentence, and word boundaries."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= chunk_size:
        return [stripped]

    if not separators:
        return [
            stripped[i : i + chunk_size].strip()
            for i in range(0, len(stripped), chunk_size)
            if stripped[i : i + chunk_size].strip()
        ]

    sep = separators[0]
    remaining_seps = separators[1:]

    if sep == "__SENTENCE__":
        parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(stripped) if p.strip()]
        joiner = " "
    else:
        parts = [p.strip() for p in stripped.split(sep) if p.strip()]
        joiner = sep

    if len(parts) <= 1:
        return _split_atomically(stripped, chunk_size, remaining_seps)

    segments: list[str] = []
    current = ""
    for part in parts:
        if len(part) > chunk_size:
            if current:
                segments.append(current)
                current = ""
            segments.extend(_split_atomically(part, chunk_size, remaining_seps))
            continue

        candidate = f"{current}{joiner}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                segments.append(current)
            current = part

    if current:
        segments.append(current)

    return segments


def _extract_word_aligned_overlap(text: str, overlap_size: int) -> str:
    """Return up to `overlap_size` trailing characters aligned to a word boundary."""
    if overlap_size <= 0 or not text:
        return ""
    if len(text) <= overlap_size:
        return text

    tail = text[-overlap_size:]
    first_space = tail.find(" ")
    if 0 <= first_space < len(tail) - 1:
        tail = tail[first_space + 1 :]
    return tail.strip()


def recursive_chunk_text(
    text: str,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> list[str]:
    """Split text recursively by paragraphs/sentences into ~chunk_size chunks with overlap."""
    normalized = text.strip()
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    separators = ["\n\n", "\n", "__SENTENCE__", "; ", ", ", " "]
    atomic_units = _split_atomically(
        normalized,
        chunk_size=max(120, chunk_size // 2),
        separators=separators,
    )
    if not atomic_units:
        return []

    chunks: list[str] = []
    current = ""

    for unit in atomic_units:
        candidate = f"{current} {unit}".strip() if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            overlap = _extract_word_aligned_overlap(current, chunk_overlap)
            max_allowed_overlap = max(0, chunk_size - len(unit) - 1)
            if len(overlap) > max_allowed_overlap:
                overlap = _extract_word_aligned_overlap(overlap, max_allowed_overlap)
            current = f"{overlap} {unit}".strip() if overlap else unit
        else:
            current = unit

        if len(current) > chunk_size:
            for hard_slice in _split_atomically(current, chunk_size, [" "]):
                chunks.append(hard_slice)
            current = ""

    if current:
        chunks.append(current)

    return chunks


def extract_and_chunk_pdf(
    pdf_bytes: bytes,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
    min_extracted_chars: int = 50,
) -> ParsedPdfResult:
    """Extract text page-by-page using pdfplumber, clean noise, and chunk with page metadata."""
    if not pdf_bytes:
        raise InvalidPdfError("Uploaded file is empty.")

    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            page_count = len(pdf.pages)
            if page_count == 0:
                raise InvalidPdfError("PDF contains zero pages.")

            raw_pages_lines: list[list[str]] = []
            for page in pdf.pages:
                raw_text = page.extract_text(x_tolerance=2, y_tolerance=3) or ""
                normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
                lines = [line for line in normalized.split("\n") if line.strip()]
                raw_pages_lines.append(lines)
    except InvalidPdfError:
        raise
    except Exception as exc:
        raise InvalidPdfError(
            "Unable to read PDF file. Ensure it is a valid, unencrypted PDF."
        ) from exc

    header_patterns, footer_patterns = _detect_running_edge_patterns(raw_pages_lines)

    cleaned_pages: list[tuple[int, str]] = []
    page_texts: dict[int, str] = {}
    total_non_whitespace = 0
    for page_num, lines in enumerate(raw_pages_lines, start=1):
        cleaned = _clean_page_lines(lines, header_patterns, footer_patterns)
        if cleaned:
            cleaned_pages.append((page_num, cleaned))
            page_texts[page_num] = cleaned
            total_non_whitespace += len(re.sub(r"\s+", "", cleaned))

    if total_non_whitespace < min_extracted_chars:
        raise InvalidPdfError(
            "PDF contains insufficient extractable text (it appears empty or scanned). "
            "Please upload a text-based PDF."
        )

    chunks: list[ChunkRecord] = []
    for page_num, page_text in cleaned_pages:
        page_chunks = recursive_chunk_text(
            page_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for idx, chunk_text in enumerate(page_chunks, start=1):
            chunks.append(
                ChunkRecord(
                    chunk_id=f"p{page_num}_c{idx:03d}",
                    page=page_num,
                    text=chunk_text,
                )
            )

    if not chunks:
        raise InvalidPdfError("PDF text could not be segmented into valid chunks.")

    return ParsedPdfResult(
        page_count=page_count,
        extracted_pages=len(cleaned_pages),
        chunks=chunks,
        page_texts=page_texts,
    )


def _rasterize_xref_to_png(
    doc: pymupdf.Document,
    xref: int,
    smask: int,
    min_dim: int,
) -> tuple[bytes, int, int] | None:
    """Decode an embedded PDF image xref into PNG bytes if it meets size thresholds."""
    try:
        pix = pymupdf.Pixmap(doc, xref)
        if pix.width < min_dim or pix.height < min_dim:
            return None
        if smask > 0:
            if pix.colorspace is None or pix.colorspace.n not in (1, 3):
                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            mask = pymupdf.Pixmap(doc, smask)
            pix = pymupdf.Pixmap(pix, mask)
        elif pix.colorspace is None or pix.colorspace.n not in (1, 3):
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        return pix.tobytes("png"), pix.width, pix.height
    except Exception:
        extracted = doc.extract_image(xref)
        raw_bytes = extracted.get("image") if extracted else None
        if not raw_bytes:
            return None
        try:
            with PILImage.open(io.BytesIO(raw_bytes)) as pil_img:
                width, height = pil_img.size
                if width < min_dim or height < min_dim:
                    return None
                target_mode = "RGBA" if pil_img.mode in ("RGBA", "LA", "P") else "RGB"
                buf = io.BytesIO()
                pil_img.convert(target_mode).save(buf, format="PNG")
                return buf.getvalue(), width, height
        except Exception:
            return None


def _rect_overlap_containment(rect_a: pymupdf.Rect, rect_b: pymupdf.Rect) -> float:
    """Return intersection area divided by the smaller rectangle's area."""
    inter = rect_a & rect_b
    if inter.is_empty:
        return 0.0
    min_area = min(rect_a.get_area(), rect_b.get_area())
    if min_area <= 0:
        return 0.0
    return inter.get_area() / min_area


def _pad_and_clip_rect(
    rect: pymupdf.Rect,
    page_rect: pymupdf.Rect,
    pad: float = 10.0,
) -> pymupdf.Rect:
    """Expand a rectangle slightly for labels/margins while keeping it within page bounds."""
    expanded = pymupdf.Rect(
        rect.x0 - pad,
        rect.y0 - pad,
        rect.x1 + pad,
        rect.y1 + pad,
    )
    return expanded & page_rect


def _is_full_page_frame(rect: pymupdf.Rect, page_rect: pymupdf.Rect) -> bool:
    """Detect decorative outer page borders or full-page canvas layers."""
    if page_rect.width <= 0 or page_rect.height <= 0:
        return False
    return (
        rect.width >= page_rect.width * 0.85
        and rect.height >= page_rect.height * 0.85
    )


def _is_container_or_background_drawing(
    drawing: dict,
    page_rect: pymupdf.Rect,
) -> bool:
    """Exclude page frames, callout/banner boxes, and wide divider rules before clustering."""
    if page_rect.width <= 0 or page_rect.height <= 0:
        return False
    rect = pymupdf.Rect(drawing["rect"])
    w_ratio = rect.width / page_rect.width
    h_ratio = rect.height / page_rect.height

    if w_ratio >= 0.65 and h_ratio >= 0.50:
        return True
    # Wide tinted banner/callout header boxes.
    if drawing.get("fill") is not None and w_ratio >= 0.45 and rect.height >= 16:
        return True
    # Wide unfilled container/callout border boxes (e.g. Activity boxes).
    if drawing.get("fill") is None and w_ratio >= 0.45 and h_ratio >= 0.10:
        return True
    # Wide horizontal divider/rule strokes.
    if w_ratio >= 0.65 and rect.height <= 4:
        return True
    return False


def _has_meaningful_visual_content(pix: pymupdf.Pixmap) -> bool:
    """Reject nearly-blank white or uniform single-color rendered crops."""
    if pix.width <= 0 or pix.height <= 0 or pix.n <= 0:
        return False
    arr = np.frombuffer(pix.samples, dtype=np.uint8)
    expected = pix.width * pix.height * pix.n
    if arr.size < expected:
        return True
    pixels = arr[:expected].reshape(-1, pix.n)
    color_channels = pixels[:, :3] if pix.n >= 3 else pixels[:, :1]
    return float(np.std(color_channels)) >= 4.0


def _png_has_meaningful_visual_content(png_bytes: bytes) -> bool:
    """Check whether PNG bytes contain non-blank, non-uniform visual content."""
    try:
        with PILImage.open(io.BytesIO(png_bytes)) as img:
            rgb = img.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8)
            return float(np.std(arr)) >= 4.0
    except Exception:
        return True


def _count_prose_words_inside(
    rect: pymupdf.Rect,
    prose_blocks: list[tuple[pymupdf.Rect, str]],
) -> int:
    """Count words belonging to multi-line body prose blocks enclosed within rect."""
    total = 0
    for b_rect, b_text in prose_blocks:
        if b_rect.get_area() <= 0:
            continue
        inter = rect & b_rect
        if inter.is_empty:
            continue
        if inter.get_area() / b_rect.get_area() >= 0.50:
            total += len(b_text.split())
    return total


def _extract_page_text_roles(
    page: pymupdf.Page,
) -> tuple[
    list[tuple[pymupdf.Rect, str]],
    list[pymupdf.Rect],
    list[tuple[pymupdf.Rect, str]],
]:
    """Classify text on a page into prose blocks, Fig/Figure captions, and short diagram labels."""
    prose_blocks: list[tuple[pymupdf.Rect, str]] = []
    caption_rects: list[pymupdf.Rect] = []
    label_rects: list[tuple[pymupdf.Rect, str]] = []

    page_dict = page.get_text("dict")
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        lines = block.get("lines", [])
        if not lines:
            continue

        line_items: list[tuple[pymupdf.Rect, str]] = []
        for line in lines:
            spans = line.get("spans", [])
            line_text = " ".join("".join(s.get("text", "") for s in spans).split())
            if line_text:
                line_items.append((pymupdf.Rect(line["bbox"]), line_text))
        if not line_items:
            continue

        block_rect = pymupdf.Rect(block["bbox"])

        caption_line_indices: set[int] = set()
        cap_idx = 0
        while cap_idx < len(line_items):
            l_rect, l_text = line_items[cap_idx]
            if _FIGURE_CAPTION_RE.match(l_text) and (
                _FIGURE_CAPTION_PUNCT_RE.match(l_text) or len(l_text) <= 180
            ):
                cap_box = pymupdf.Rect(l_rect)
                caption_line_indices.add(cap_idx)
                cap_len = len(l_text)
                j = cap_idx + 1
                while j < len(line_items) and j <= cap_idx + 3:
                    next_rect, next_text = line_items[j]
                    if _FIGURE_CAPTION_RE.match(next_text):
                        break
                    if next_rect.y0 - cap_box.y1 <= 10 and cap_len + len(next_text) <= 240:
                        cap_box |= next_rect
                        caption_line_indices.add(j)
                        cap_len += len(next_text)
                        j += 1
                    else:
                        break
                caption_rects.append(cap_box)
                cap_idx = j
            else:
                cap_idx += 1

        if len(caption_line_indices) == len(line_items):
            continue

        non_caption_text = " ".join(
            text for idx, (_, text) in enumerate(line_items) if idx not in caption_line_indices
        ).strip()
        if not non_caption_text:
            continue

        is_prose = (
            len(non_caption_text) >= 45
            or len(non_caption_text.split()) >= 8
            or bool(_SECTION_HEADING_RE.match(non_caption_text))
        )
        if is_prose:
            for idx, (l_rect, l_text) in enumerate(line_items):
                if idx not in caption_line_indices:
                    prose_blocks.append((l_rect, l_text))
        else:
            label_rects.append((block_rect, non_caption_text))

    # Merge faux-bold/overprinted duplicate captions sharing the same row & horizontal span.
    merged_captions: list[pymupdf.Rect] = []
    for cap in sorted(caption_rects, key=lambda r: (r.y0, r.x0)):
        merged = False
        for idx, existing in enumerate(merged_captions):
            same_row = min(cap.y1, existing.y1) - max(cap.y0, existing.y0) >= -4
            horiz_touch = min(cap.x1, existing.x1) - max(cap.x0, existing.x0) >= -12
            if same_row and horiz_touch:
                merged_captions[idx] = existing | cap
                merged = True
                break
        if not merged:
            merged_captions.append(cap)

    return prose_blocks, merged_captions, label_rects


def _extract_page_vector_and_figure_rects(
    page: pymupdf.Page,
    panel_raster_rects: list[pymupdf.Rect],
    prose_blocks: list[tuple[pymupdf.Rect, str]],
    caption_rects: list[pymupdf.Rect],
    label_rects: list[tuple[pymupdf.Rect, str]],
    filtered_drawings: list[dict],
) -> list[tuple[pymupdf.Rect, bool]]:
    """Detect tight Figure-captioned regions and standalone vector drawing clusters.

    Returns list of (rect, is_captioned) sorted top-to-bottom.
    """
    page_rect = page.rect
    page_area = max(page_rect.get_area(), 1.0)

    clusters: list[pymupdf.Rect] = []
    if filtered_drawings:
        for cluster in page.cluster_drawings(
            drawings=filtered_drawings,
            x_tolerance=12,
            y_tolerance=12,
        ):
            c_rect = pymupdf.Rect(cluster)
            if c_rect.get_area() / page_area >= 0.55:
                continue
            clusters.append(c_rect)

    visual_parts: list[tuple[str, int, pymupdf.Rect]] = []
    for idx, c_rect in enumerate(clusters):
        visual_parts.append(("cluster", idx, c_rect))
    for idx, r_rect in enumerate(panel_raster_rects):
        visual_parts.append(("raster", idx, r_rect))

    sorted_captions = sorted(caption_rects, key=lambda r: (r.y0, r.x0))
    max_caption_height = page_rect.height * 0.35

    caption_windows: list[tuple[float, float, float]] = []
    mid_x = (page_rect.x0 + page_rect.x1) / 2.0
    left_prose = [b for b, _ in prose_blocks if b.x1 <= mid_x + 25]
    right_prose = [b for b, _ in prose_blocks if b.x0 >= mid_x - 25]
    is_two_column = len(left_prose) >= 2 and len(right_prose) >= 2

    for i, cap_rect in enumerate(sorted_captions):
        win_x0 = page_rect.x0 + 8
        win_x1 = page_rect.x1 - 8
        if is_two_column:
            if cap_rect.x1 <= mid_x + 25:
                win_x1 = min(win_x1, mid_x + 15)
            elif cap_rect.x0 >= mid_x - 25:
                win_x0 = max(win_x0, mid_x - 15)

        for j, other_cap in enumerate(sorted_captions):
            if i == j:
                continue
            if abs(other_cap.y0 - cap_rect.y0) <= 45:
                cap_cx = (cap_rect.x0 + cap_rect.x1) / 2.0
                other_cx = (other_cap.x0 + other_cap.x1) / 2.0
                split_x = (cap_cx + other_cx) / 2.0
                if other_cx < cap_cx:
                    win_x0 = max(win_x0, split_x)
                elif other_cx > cap_cx:
                    win_x1 = min(win_x1, split_x)

        ceiling_y = max(page_rect.y0, cap_rect.y0 - max_caption_height)
        for j, other_cap in enumerate(sorted_captions):
            if i == j or other_cap.y1 > cap_rect.y0 - 8:
                continue
            if min(other_cap.x1, win_x1) - max(other_cap.x0, win_x0) > 10:
                ceiling_y = max(ceiling_y, other_cap.y1 + 4)

        caption_windows.append((win_x0, win_x1, ceiling_y))

    parts_by_caption: dict[int, list[pymupdf.Rect]] = {i: [] for i in range(len(sorted_captions))}
    used_cluster_indices: set[int] = set()

    for kind, orig_idx, part in visual_parts:
        part_cx = (part.x0 + part.x1) / 2.0
        part_cy = (part.y0 + part.y1) / 2.0
        best_cap_idx: int | None = None
        best_score: float = float("inf")

        for cap_idx, cap_rect in enumerate(sorted_captions):
            win_x0, win_x1, ceiling_y = caption_windows[cap_idx]
            if part_cy > cap_rect.y1 + 20 or part.y1 > cap_rect.y1 + 65:
                continue
            if part.y1 < ceiling_y - 10 or part.y0 < ceiling_y - 45:
                continue

            horiz_overlap = min(part.x1, win_x1) - max(part.x0, win_x0)
            if horiz_overlap < min(16.0, part.width * 0.35):
                continue

            gap_top = part.y1
            gap_bottom = cap_rect.y0
            if gap_bottom - gap_top > 8:
                check_x0 = max(win_x0, min(part.x0, cap_rect.x0))
                check_x1 = min(win_x1, max(part.x1, cap_rect.x1))
                blocked_by_prose = False
                for p_rect, _ in prose_blocks:
                    if p_rect.y0 >= gap_top - 4 and p_rect.y1 <= gap_bottom + 4:
                        if min(p_rect.x1, check_x1) - max(p_rect.x0, check_x0) >= 24:
                            blocked_by_prose = True
                            break
                if blocked_by_prose:
                    continue

            cap_cx = (cap_rect.x0 + cap_rect.x1) / 2.0
            vert_dist = max(0.0, cap_rect.y0 - part.y1)
            horiz_dist = abs(part_cx - cap_cx)
            score = vert_dist + 0.35 * horiz_dist
            if score < best_score:
                best_score = score
                best_cap_idx = cap_idx

        if best_cap_idx is not None:
            parts_by_caption[best_cap_idx].append(part)
            if kind == "cluster":
                used_cluster_indices.add(orig_idx)

    figure_entries: list[tuple[pymupdf.Rect, bool]] = []
    for cap_idx, cap_rect in enumerate(sorted_captions):
        win_x0, win_x1, ceiling_y = caption_windows[cap_idx]
        matched_parts = parts_by_caption[cap_idx]

        prose_ceiling = ceiling_y
        visual_top = min((p.y0 for p in matched_parts), default=cap_rect.y0)
        for p_rect, _ in prose_blocks:
            if p_rect.y1 <= visual_top + 6 and p_rect.y1 >= ceiling_y - 12:
                if min(p_rect.x1, win_x1) - max(p_rect.x0, win_x0) >= 24:
                    prose_ceiling = max(prose_ceiling, p_rect.y1 + 4)

        if matched_parts:
            combined = pymupdf.Rect(cap_rect)
            for part in matched_parts:
                combined |= part
            expanded_for_labels = pymupdf.Rect(
                max(win_x0, combined.x0 - 24),
                max(prose_ceiling, combined.y0 - 24),
                min(win_x1, combined.x1 + 24),
                min(page_rect.y1, combined.y1 + 10),
            )
            for l_rect, _ in label_rects:
                if not (l_rect & expanded_for_labels).is_empty and l_rect.y1 <= cap_rect.y1 + 12:
                    combined |= l_rect

            combined.y0 = max(combined.y0, prose_ceiling)
            padded = _pad_and_clip_rect(combined, page_rect, pad=8.0)
            if (
                padded.get_area() / page_area <= 0.60
                and _count_prose_words_inside(padded, prose_blocks) < 45
            ):
                figure_entries.append((padded, True))
        else:
            band = pymupdf.Rect(
                max(win_x0, cap_rect.x0 - 110),
                prose_ceiling,
                min(win_x1, cap_rect.x1 + 110),
                cap_rect.y0 + 4,
            )
            local_parts: list[pymupdf.Rect] = [
                pymupdf.Rect(d["rect"])
                for d in filtered_drawings
                if not (pymupdf.Rect(d["rect"]) & band).is_empty
            ]
            local_labels = [
                l_rect
                for l_rect, _ in label_rects
                if not (l_rect & band).is_empty and l_rect.y1 <= cap_rect.y0 + 2
            ]
            local_parts.extend(local_labels)

            if local_parts:
                combined = pymupdf.Rect(cap_rect)
                for lp in local_parts:
                    combined |= lp
                combined.y0 = max(combined.y0, prose_ceiling)
                padded = _pad_and_clip_rect(combined, page_rect, pad=8.0)
                if (
                    padded.get_area() / page_area <= 0.55
                    and _count_prose_words_inside(padded, prose_blocks) < 45
                ):
                    figure_entries.append((padded, True))
            elif cap_rect.y0 - prose_ceiling >= 48:
                crop_x0 = max(win_x0, cap_rect.x0 - 70)
                crop_x1 = min(win_x1, cap_rect.x1 + 70)
                candidate = _pad_and_clip_rect(
                    pymupdf.Rect(crop_x0, prose_ceiling, crop_x1, cap_rect.y1),
                    page_rect,
                    pad=6.0,
                )
                if (
                    candidate.get_area() / page_area <= 0.45
                    and _count_prose_words_inside(candidate, prose_blocks) < 35
                ):
                    figure_entries.append((candidate, True))

    for idx, c_rect in enumerate(clusters):
        if idx in used_cluster_indices:
            continue
        padded = _pad_and_clip_rect(c_rect, page_rect, pad=8.0)
        if padded.get_area() / page_area > 0.50:
            continue
        if _count_prose_words_inside(padded, prose_blocks) >= 25:
            continue
        if any(_rect_overlap_containment(padded, existing) >= 0.40 for existing, _ in figure_entries):
            continue
        figure_entries.append((padded, False))

    deduped: list[tuple[pymupdf.Rect, bool]] = []
    for rect, is_cap in sorted(
        figure_entries,
        key=lambda item: (-int(item[1]), item[0].get_area()),
    ):
        if any(_rect_overlap_containment(rect, kept) >= 0.45 for kept, _ in deduped):
            continue
        deduped.append((rect, is_cap))

    return sorted(deduped, key=lambda item: (item[0].y0, item[0].x0))


def extract_pdf_images(
    pdf_bytes: bytes,
    output_dir: Path,
    max_images: int = 40,
    min_dimension: int = 120,
) -> list[ExtractedImage]:
    """Extract embedded raster images plus tight vector/captioned figures as PNGs."""
    if not pdf_bytes or max_images <= 0:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    for stale_png in output_dir.glob("*.png"):
        stale_png.unlink(missing_ok=True)

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise InvalidPdfError("Unable to open PDF for image extraction.") from exc

    decoded_by_xref: dict[int, tuple[bytes, int, int, str] | None] = {}
    hash_page_hits: dict[str, set[int]] = {}
    hash_large_hits: Counter[str] = Counter()
    per_page_rasters: dict[
        int, list[tuple[pymupdf.Rect | None, int, bytes, str, bool]]
    ] = {}

    with doc:
        num_pages = len(doc)
        for page_idx, page in enumerate(doc):
            page_area = max(page.rect.get_area(), 1.0)
            page_list: list[tuple[pymupdf.Rect | None, int, bytes, str, bool]] = []
            seen_page_xrefs: set[int] = set()
            for img_tuple in page.get_images(full=True):
                xref = int(img_tuple[0])
                smask = int(img_tuple[1]) if len(img_tuple) > 1 else 0
                if xref in seen_page_xrefs:
                    continue
                seen_page_xrefs.add(xref)

                if xref not in decoded_by_xref:
                    decoded = _rasterize_xref_to_png(doc, xref, smask, 20)
                    if decoded is None:
                        decoded_by_xref[xref] = None
                    else:
                        png_bytes, width, height = decoded
                        if width < 20 or height < 20 or not _png_has_meaningful_visual_content(png_bytes):
                            decoded_by_xref[xref] = None
                        else:
                            digest = hashlib.sha256(png_bytes).hexdigest()
                            decoded_by_xref[xref] = (png_bytes, width, height, digest)

                cached = decoded_by_xref[xref]
                if cached is None:
                    continue
                png_bytes, width, height, digest = cached

                on_page_rects = [
                    pymupdf.Rect(r)
                    for r in page.get_image_rects(xref)
                    if not pymupdf.Rect(r).is_empty
                ]
                primary_rect = on_page_rects[0] if on_page_rects else None
                hash_page_hits.setdefault(digest, set()).add(page_idx)
                if primary_rect is not None and primary_rect.get_area() >= page_area * 0.25:
                    hash_large_hits[digest] += 1

                if primary_rect is not None and _is_full_page_frame(primary_rect, page.rect):
                    continue

                meets_min_dim = width >= min_dimension and height >= min_dimension
                page_list.append((primary_rect, width * height, png_bytes, digest, meets_min_dim))
            per_page_rasters[page_idx] = page_list

        watermark_hashes = {
            digest
            for digest, pages in hash_page_hits.items()
            if (num_pages >= 3 and len(pages) >= 3)
            or (num_pages >= 2 and len(pages) >= 2 and hash_large_hits[digest] >= 2)
        }

        seen_hashes: set[str] = set()
        candidates: list[tuple[bool, int, int, int, bytes]] = []
        order_counter = 0

        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1
            page_area = max(page.rect.get_area(), 1.0)
            prose_blocks, caption_rects, label_rects = _extract_page_text_roles(page)

            filtered_drawings = [
                d
                for d in page.get_drawings()
                if not _is_container_or_background_drawing(d, page.rect)
            ]

            raster_items: list[tuple[pymupdf.Rect | None, int, bytes, str, bool]] = []
            panel_raster_rects: list[pymupdf.Rect] = []
            for r_rect, r_area, r_bytes, digest, meets_min_dim in per_page_rasters.get(page_idx, []):
                if digest in watermark_hashes:
                    continue
                if (
                    r_rect is not None
                    and r_rect.get_area() / page_area >= 0.30
                    and _count_prose_words_inside(r_rect, prose_blocks) >= 50
                ):
                    continue
                raster_items.append((r_rect, r_area, r_bytes, digest, meets_min_dim))
                if r_rect is not None and r_rect.width >= 20 and r_rect.height >= 20:
                    panel_raster_rects.append(r_rect)

            vector_figure_entries = _extract_page_vector_and_figure_rects(
                page=page,
                panel_raster_rects=panel_raster_rects,
                prose_blocks=prose_blocks,
                caption_rects=caption_rects,
                label_rects=label_rects,
                filtered_drawings=filtered_drawings,
            )

            skip_figure_indices: set[int] = set()
            for r_rect, r_area, r_bytes, digest, meets_min_dim in raster_items:
                covered_by_composite = False
                raster_is_captioned = False
                if r_rect is not None:
                    for f_idx, (f_rect, f_captioned) in enumerate(vector_figure_entries):
                        if _rect_overlap_containment(r_rect, f_rect) >= 0.50:
                            if f_captioned or f_rect.get_area() > max(r_rect.get_area() * 1.15, 1.0):
                                covered_by_composite = True
                            else:
                                raster_is_captioned = raster_is_captioned or f_captioned
                                skip_figure_indices.add(f_idx)
                if covered_by_composite or not meets_min_dim:
                    continue

                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                order_counter += 1
                candidates.append((raster_is_captioned, r_area, page_num, order_counter, r_bytes))

            for f_idx, (f_rect, f_captioned) in enumerate(vector_figure_entries):
                if f_idx in skip_figure_indices:
                    continue
                pix = page.get_pixmap(clip=f_rect, dpi=150)
                if pix.width < min_dimension or pix.height < min_dimension:
                    continue
                if not _has_meaningful_visual_content(pix):
                    continue
                png_bytes = pix.tobytes("png")
                digest = hashlib.sha256(png_bytes).hexdigest()
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                order_counter += 1
                candidates.append(
                    (f_captioned, pix.width * pix.height, page_num, order_counter, png_bytes)
                )

    if not candidates:
        return []

    selected = sorted(
        candidates,
        key=lambda item: (-int(item[0]), -item[1], item[2], item[3]),
    )[:max_images]
    ordered = sorted(selected, key=lambda item: (item[2], item[3]))

    saved_images: list[ExtractedImage] = []
    per_page_counts: Counter[int] = Counter()
    for _, _, page_num, _, png_bytes in ordered:
        per_page_counts[page_num] += 1
        filename = f"page_{page_num}_img_{per_page_counts[page_num]:02d}.png"
        file_path = output_dir / filename
        file_path.write_bytes(png_bytes)
        saved_images.append(
            ExtractedImage(
                filename=filename,
                page=page_num,
                file_path=file_path,
            )
        )

    return saved_images
