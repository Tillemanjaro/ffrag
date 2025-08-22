# rag.py
from __future__ import annotations

import os
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb import Settings
from chromadb.api.types import EmbeddingFunction
from sentence_transformers import SentenceTransformer
import numpy as np

# ---- intent router (your file) ----
# query_router.py must define: interpret_intent(query:str)->Dict[str,Any]
from query_router import interpret_intent


# =============================================================================
# Config
# =============================================================================

STORE_DIR = os.getenv("CHROMA_PATH", "chroma_store")
COLLECTION = os.getenv("CHROMA_COLLECTION", "ff_docs")
EMBED_MODEL_NAME = os.getenv("RAG_EMBED_MODEL", "all-MiniLM-L6-v2")

# Silence Chroma telemetry noise
os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")
os.environ.setdefault("CHROMA_TELEMETRY_IMPLEMENTATION", "noop")

_embed_model: Optional[SentenceTransformer] = None


# =============================================================================
# Embeddings
# =============================================================================

def _get_embedder() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        print(f"[Embeddings] Loading SentenceTransformer: {EMBED_MODEL_NAME}")
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


class SBertEF(EmbeddingFunction):
    """Chroma EmbeddingFunction adapter for sentence-transformers."""

    def __call__(self, input: List[str]) -> List[List[float]]:
        model = _get_embedder()
        vecs = model.encode(input, show_progress_bar=False, normalize_embeddings=True)
        if isinstance(vecs, np.ndarray):
            vecs = vecs.tolist()
        return vecs  # type: ignore[return-value]


# =============================================================================
# Chroma client/collection
# =============================================================================

def _client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(
        path=STORE_DIR,
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )


def _coll():
    client = _client()
    ef = SBertEF()
    try:
        return client.get_collection(COLLECTION)
    except Exception:
        return client.create_collection(COLLECTION, embedding_function=ef)


# =============================================================================
# Helpers
# =============================================================================

def _int_k(k: Optional[int], default: int = 10) -> int:
    try:
        return max(1, int(k)) if k is not None else default
    except Exception:
        return default


def _and_where(conditions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Chroma 0.5.x wants a single top-level operator."""
    return {"$and": conditions} if conditions else {}


def _source_kind_from_doc(d: Dict[str, Any]) -> str:
    meta = d.get("meta") or {}
    sk = meta.get("source_kind")
    if sk:
        return str(sk)
    src = str(d.get("source") or "")
    if src.startswith("fantasypros_adp::"):
        return "fantasypros_adp"
    if src == "sleeper_players":
        return "sleeper_players"
    if src.startswith("http"):
        return "news"
    if src.startswith("local_"):
        return "local"
    return "other"


# =============================================================================
# Index building
# =============================================================================

def build_index(ingested_path: str | Path = "data/ingested.json") -> int:
    p = Path(ingested_path)
    if not p.exists():
        raise FileNotFoundError(f"{ingested_path} not found. Run ingest first.")

    raw = json.loads(p.read_text(encoding="utf-8"))

    # De-duplicate by a stable id (fall back to source/link/title)
    seen = set()
    docs: List[Dict[str, Any]] = []
    for i, d in enumerate(raw):
        _id = d.get("id") or d.get("source") or d.get("link") or d.get("title")
        if not _id:
            _id = f"row::{i}"
        if _id in seen:
            continue
        seen.add(_id)
        docs.append({**d, "id": str(_id)})

    print(f"[Index] Loaded {len(raw)} docs; de-duplicated to {len(docs)}")

    coll = _coll()

    # Upsert in batches
    BATCH = 2000
    total = 0
    for i in range(0, len(docs), BATCH):
        chunk = docs[i : i + BATCH]
        ids, texts, metas = [], [], []
        for d in chunk:
            ids.append(str(d["id"]))
            text = d.get("text") or d.get("content") or d.get("summary") or ""
            texts.append(text if isinstance(text, str) else str(text))

            meta = dict(d.get("meta") or {})
            # normalize source_kind
            if "source_kind" not in meta:
                meta["source_kind"] = _source_kind_from_doc(d)

            # ensure simple JSON-serializable scalars in meta
            for key in list(meta.keys()):
                v = meta[key]
                if isinstance(v, (list, dict)):
                    # keep simple first value for lists; stringify otherwise
                    meta[key] = v[0] if isinstance(v, list) and v else str(v)

            metas.append(meta)

        coll.upsert(ids=ids, documents=texts, metadatas=metas)
        total += len(chunk)

    print(f"[Index] Indexed/updated {total} docs into '{COLLECTION}'")
    return total


def reset_index():
    client = _client()
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    _coll()  # recreate empty collection


def _ensure_index_built(ingested_path: str | Path = "data/ingested.json"):
    coll = _coll()
    try:
        count = coll.count()
    except Exception:
        count = 0
    if count == 0:
        build_index(ingested_path)


# =============================================================================
# Retrieval
# =============================================================================

def _query_coll(query: str, k: int, where: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    coll = _coll()
    res = coll.query(
        query_texts=[query],
        n_results=max(1, int(k)),
        where=where or {},
        include=["documents", "metadatas", "distances"],
    )
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    hits: List[Dict[str, Any]] = []
    for text, meta, dist in zip(docs, metas, dists):
        hits.append(
            {
                "text": text,
                "meta": meta or {},
                "score": 1.0 - float(dist),
            }
        )
    return hits


def retrieve(query: str, k: int | None = 10, where: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    return _query_coll(query, _int_k(k, default=10), where=where)


def smart_retrieve(query: str, k: int | None = 10, source_aware: bool = True) -> List[Dict[str, Any]]:
    intent = interpret_intent(query)
    pos = intent.get("position")
    topn = intent.get("top_n")
    draft_pick = intent.get("draft_pick")
    league = intent.get("league_size")  # may be None
    round_ = intent.get("round")

    base_k = _int_k(k, default=10)
    fetch_k = max(base_k, (topn or 10) * 4)  # overfetch to ensure enough ADP items

    if source_aware:
        # If the question references an overall draft pick, grab items near that rank.
        if isinstance(draft_pick, int) and draft_pick > 0:
            league = league or 12
            overall = draft_pick  # round-one heuristic
            start = max(1, overall - 3)
            end = overall + 3
            where = _and_where(
                [
                    {"source_kind": {"$eq": "fantasypros_adp"}},
                    {"rank_num": {"$gte": int(start)}},
                    {"rank_num": {"$lte": int(end)}},
                ]
            )
            return retrieve(query, k=fetch_k, where=where)

        # If position is specified, filter ADP on that pos.
        if pos:
            where = _and_where(
                [
                    {"source_kind": {"$eq": "fantasypros_adp"}},
                    {"pos": {"$eq": str(pos)}},
                ]
            )
            return retrieve(query, k=fetch_k, where=where)

        # Default: prefer ADP first
        where = _and_where([{"source_kind": {"$eq": "fantasypros_adp"}}])
        hits = retrieve(query, k=fetch_k, where=where)
        if hits:
            return hits

    # Fallback: general semantic retrieval
    return retrieve(query, k=fetch_k, where=None)


# =============================================================================
# Answer generation
# =============================================================================

def _sort_adp(hits: List[Dict[str, Any]]) -> None:
    def keyer(h: Dict[str, Any]):
        m = h.get("meta", {})
        rn = m.get("rank_num")
        adp = m.get("adp")
        rn_key = rn if isinstance(rn, int) else 10**7
        adp_key = adp if isinstance(adp, (int, float)) else 10**7
        return (rn_key, adp_key)
    hits.sort(key=keyer)


def generate_answer(
    query: str,
    hits: Optional[List[Dict[str, Any]]] = None,
    k: int | None = 10,
    source_aware: bool = True,
) -> str:
    intent = interpret_intent(query)
    pos = intent.get("position")
    topn = intent.get("top_n")
    draft_pick = intent.get("draft_pick")
    league = intent.get("league_size")

    if not hits:
        hits = smart_retrieve(query, k=k, source_aware=source_aware)

    adp_hits = [h for h in hits if (h.get("meta", {}).get("source_kind") == "fantasypros_adp")]

    # If we need more ADP to fulfill a top-N request, fetch more.
    need_n = topn if isinstance(topn, int) else (10 if pos else None)
    if pos and need_n and len(adp_hits) < need_n:
        extra = smart_retrieve(query, k=(need_n * 5), source_aware=True)
        adp_hits = [h for h in extra if (h.get("meta", {}).get("source_kind") == "fantasypros_adp")]

    # Draft-pick focused answer
    if isinstance(draft_pick, int) and draft_pick > 0 and adp_hits:
        _sort_adp(adp_hits)
        league = league or 12
        lines: List[str] = []
        for i, h in enumerate(adp_hits[:10], 1):
            m = h.get("meta", {})
            player = m.get("player") or m.get("name") or "—"
            team = m.get("team") or "—"
            adp = m.get("adp_formatted") or m.get("adp") or "—"
            rn = m.get("rank_num")
            tail = f", Rank {rn}" if isinstance(rn, int) else ""
            lines.append(f"{i}. {player} ({team}) — ADP {adp}{tail}")
        title = f"Best options near pick {draft_pick} in a {league}-team PPR (FantasyPros ADP)"
        return f"**{title}**\n\n" + "\n".join(lines)

    # Top-N by position answer
    if pos and adp_hits:
        _sort_adp(adp_hits)
        if isinstance(topn, int) and topn > 0:
            adp_hits = adp_hits[:topn]
        lines: List[str] = []
        for i, h in enumerate(adp_hits, 1):
            m = h.get("meta", {})
            player = m.get("player") or m.get("name") or "—"
            team = m.get("team") or "—"
            adp = m.get("adp_formatted") or m.get("adp") or "—"
            rn = m.get("rank_num")
            tail = f", Rank {rn}" if isinstance(rn, int) else ""
            lines.append(f"{i}. {player} ({team}) — ADP {adp}{tail}")
        n_show = len(lines)
        title_n = topn if isinstance(topn, int) and topn > 0 else n_show
        return f"**Top {title_n} {pos}s by FantasyPros ADP**\n\n" + "\n".join(lines)

    # Fallback – summarize sources
    bullets: List[str] = []
    for i, h in enumerate(hits[:6], 1):
        m = h.get("meta", {}) or {}
        src_kind = m.get("source_kind") or _source_kind_from_doc({"meta": m, "source": m.get("source", "")})
        title = m.get("title") or m.get("player") or m.get("name") or ""
        label = src_kind.replace("_", " ").title()
        bullets.append(f"{i}. {label}" + (f" — {title}" if title else ""))
    return (
        "The retrieved context didn’t yield a clear ADP list for that query. "
        "Try specifying position (e.g., 'top 10 WRs in PPR') or a draft pick (e.g., '4th pick in a 10-team').\n\n"
        "Sources used:\n" + ("\n".join(bullets) if bullets else "—")
    )


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="(Re)build index from data/ingested.json")
    ap.add_argument("--query", type=str, help="Run a quick retrieval and print answer")
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    if args.build:
        reset_index()
        build_index("data/ingested.json")

    if args.query:
        _ensure_index_built("data/ingested.json")
        print(generate_answer(args.query, k=args.k))
