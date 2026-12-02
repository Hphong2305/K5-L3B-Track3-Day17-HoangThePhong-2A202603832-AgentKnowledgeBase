"""Part 2a — Chunking.

Two strategies so you can *measure* the difference in the benchmark:

  fixed    - sliding window of N characters (the naive baseline, provided)
  heading  - one chunk per markdown section, prefixed with a breadcrumb
             "Page title > H2 > H3" so a chunk still makes sense out of context (you write it)

Every chunk is a dict:
    {"id": "graph-nexus-features-pdf-export#3", "slug": ..., "title": ..., "section": ...,
     "breadcrumb": "PDF Export > Dependencies", "text": "PDF Export > Dependencies\n\nNone. ..."}
"""
from __future__ import annotations

import re

from .crawl import load_pages

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE = re.compile(r"^```")


def fixed_chunks(page: dict, size: int = 1200, overlap: int = 200) -> list[dict]:
    """Naive baseline: cut the page body every `size` characters with `overlap`."""
    body = page["markdown"]
    out, start, i = [], 0, 0
    while start < len(body):
        text = body[start:start + size]
        out.append(_chunk(page, i, page["title"], text))
        i += 1
        start += size - overlap
    return out


def _split_body(body: str, max_chars: int) -> list[str]:
    """Split a section body on blank lines into pieces up to ~max_chars."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body.strip()) if p.strip()]
    if not paragraphs:
        return []

    pieces: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            for start in range(0, len(para), max_chars):
                pieces.append(para[start : start + max_chars].strip())
            continue

        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                pieces.append(current)
            current = para

    if current:
        pieces.append(current)

    return pieces


def heading_chunks(page: dict, max_chars: int = 2000) -> list[dict]:
    """One chunk per section, text prefixed with its breadcrumb."""
    title = page["title"].strip()
    lines = page["markdown"].splitlines()

    in_fence = False
    heading_stack: list[tuple[int, str]] = []  # (level, heading_text) for H2..H6
    body_lines: list[str] = []
    out: list[dict] = []
    chunk_idx = 0

    def current_breadcrumb() -> str:
        parts = [title] + [h for _, h in heading_stack]
        return " > ".join(p for p in parts if p)

    def flush_section() -> None:
        nonlocal chunk_idx
        raw_body = "\n".join(body_lines).strip()
        if not raw_body:
            return
        breadcrumb = current_breadcrumb()
        for piece in _split_body(raw_body, max_chars):
            text = f"{breadcrumb}\n\n{piece}"
            out.append(_chunk(page, chunk_idx, breadcrumb, text))
            chunk_idx += 1

    for line in lines:
        if _FENCE.match(line.lstrip()):
            in_fence = not in_fence
            body_lines.append(line)
            continue

        if not in_fence:
            match = _HEADING.match(line)
            if match:
                flush_section()
                body_lines = []

                level = len(match.group(1))
                heading_text = match.group(2).strip()

                if level == 1:
                    # H1 is the page title; do not repeat it, reset deeper headings
                    heading_stack = []
                else:
                    # Pop headings at same or deeper level so stack stays on current path
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, heading_text))
                continue

        body_lines.append(line)

    flush_section()
    return out


def _chunk(page: dict, i: int, breadcrumb: str, text: str) -> dict:
    return {"id": f"{page['slug']}#{i}", "slug": page["slug"], "title": page["title"],
            "section": page.get("section", ""), "breadcrumb": breadcrumb, "text": text}


def build_chunks(strategy: str = "heading", pages: list[dict] | None = None) -> list[dict]:
    pages = pages if pages is not None else load_pages()
    fn = heading_chunks if strategy == "heading" else fixed_chunks
    return [c for p in pages for c in fn(p)]


if __name__ == "__main__":
    for strategy in ("fixed", "heading"):
        chunks = build_chunks(strategy)
        sizes = sorted(len(c["text"]) for c in chunks)
        print(f"{strategy:8s} {len(chunks):5d} chunks, median {sizes[len(sizes) // 2]} chars, max {sizes[-1]}")
    sample = [c for c in build_chunks("heading") if c["slug"].endswith("pdf-export")][:3]
    for c in sample:
        print("\n---", c["id"], "|", c["breadcrumb"], "\n", c["text"][:300])
