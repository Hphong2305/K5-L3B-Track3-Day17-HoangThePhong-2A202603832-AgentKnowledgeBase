"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import Counter, deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    q = canon(question)

    candidates: list[tuple[int, str]] = []
    for n, d in g.nodes(data=True):
        if d.get("type") in ("Page", "Section"):
            continue
        lbl = canon(d.get("label", ""))
        if not lbl:
            continue
        if " " not in lbl and "." not in lbl and len(lbl) < 4:
            continue
        pattern = rf"(?<![a-z0-9.]){re.escape(lbl)}(?![a-z0-9.])"
        if re.search(pattern, q):
            candidates.append((len(lbl), n))

    candidates.sort(key=lambda item: (-item[0], item[1]))

    out: list[str] = []
    seen: set[str] = set()

    for _, n in candidates:
        if n not in seen:
            seen.add(n)
            out.append(n)

    ret = get_retriever()
    top_chunks = ret.search(question, k_pages * 3)
    bm25_pages = 0
    for c in top_chunks:
        slug = c.get("slug", "")
        pid = f"page:{slug}"
        if slug and pid in g and pid not in seen:
            seen.add(pid)
            out.append(pid)
            bm25_pages += 1
            if bm25_pages >= k_pages:
                break

    return out


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    start_set = {n for n in start if n in g}
    visited: set[str] = set(start_set)
    queue: deque[tuple[str, int]] = deque((n, 0) for n in start_set)
    seen_edges: set[tuple] = set()
    edges: list[tuple] = []

    while queue:
        node, depth = queue.popleft()
        if depth >= hops:
            continue
        if node not in start_set and g.degree(node) > HUB_DEGREE:
            continue

        incident = list(g.out_edges(node, keys=True, data=True)) + list(g.in_edges(node, keys=True, data=True))
        for u, v, k, d in incident:
            if d.get("relation") in SKIP_RELATIONS:
                continue
            edge_key = (u, v, k)
            if edge_key not in seen_edges:
                seen_edges.add(edge_key)
                edges.append((u, v, d))

            nxt = v if u == node else u
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, depth + 1))

    return visited, edges


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    - Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    - Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    q_tokens = set(tokenize(question))
    allowed_rels = {"RELATED", "LINKS_TO", "MENTIONS"}

    kept_edges = [
        (u, v, d)
        for u, v, d in edges
        if d.get("layer") == "llm" or d.get("relation") in allowed_rels
    ]
    kept_edges.sort(key=lambda item: -_edge_score(item[2], q_tokens, g, item[0], item[1]))
    top_edges = kept_edges[:MAX_FACTS]

    fact_lines: list[str] = []
    cite_counts: Counter[str] = Counter()

    for u, v, d in top_edges:
        rel = d.get("relation", "")
        src = str(d.get("source", "") or "")
        if src and f"page:{src}" in g:
            cite_counts[src] += 1

        head_lbl = _label(g, u)
        tail_lbl = _label(g, v)
        if d.get("layer") == "llm":
            ev = str(d.get("evidence", "") or "")
            fact_lines.append(f'{head_lbl} -[{rel}]-> {tail_lbl}  [{src}] "{ev}"')
        else:
            fact_lines.append(f"{head_lbl} -[{rel}]-> {tail_lbl}  [{src}]")

    candidate_slugs: set[str] = set()
    for n in nodes:
        if isinstance(n, str) and n.startswith("page:"):
            slug = n.split(":", 1)[1]
            if slug:
                candidate_slugs.add(slug)
    for src in cite_counts:
        if f"page:{src}" in g:
            candidate_slugs.add(src)

    ranked_slugs = sorted(
        candidate_slugs,
        key=lambda s: (-cite_counts[s], s),
    )
    top_slugs = ranked_slugs[:MAX_PAGES]

    ret = get_retriever()
    search_hits = ret.search(question, 40)
    best_chunk_by_slug: dict[str, dict] = {}
    for c in search_hits:
        s = c.get("slug", "")
        if s in top_slugs and s not in best_chunk_by_slug:
            best_chunk_by_slug[s] = c

    for s in top_slugs:
        if s not in best_chunk_by_slug:
            fallback = next((c for c in ret.chunks if c.get("slug") == s), None)
            if fallback is not None:
                best_chunk_by_slug[s] = fallback

    passage_lines = [
        f"[{s}] {best_chunk_by_slug[s]['text']}"
        for s in top_slugs
        if s in best_chunk_by_slug
    ]

    facts_block = "Facts:\n" + ("\n".join(fact_lines) if fact_lines else "(none)")
    passages_block = "Passages:\n" + ("\n\n".join(passage_lines) if passage_lines else "(none)")
    context = f"{facts_block}\n\n{passages_block}"

    return context, top_slugs


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])