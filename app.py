# app.py
import os
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List

import streamlit as st
from dotenv import load_dotenv

from rag import (
    build_index,
    retrieve,
    smart_retrieve,
    generate_answer,
    reset_index,
    _ensure_index_built,
)
from ingest import run_ingest, download_fantasypros_adp_csv

load_dotenv()

# -----------------------------------------------------------------------------
# Page + Title
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Fantasy Football RAG", page_icon="🏈", layout="wide")
st.title("🏈 Fantasy Football RAG")

# -----------------------------------------------------------------------------
# Sidebar controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("Data & Index")

    season = st.number_input("Season (for ADP)", min_value=2018, max_value=2100, value=2025, step=1)
    scoring = st.selectbox("Scoring", options=["PPR", "HALF", "STD"], index=0)

    colA, colB = st.columns(2)
    with colA:
        if st.button("Fetch FantasyPros ADP CSV"):
            with st.status("Fetching FantasyPros ADP…", expanded=True):
                saved = download_fantasypros_adp_csv(int(season), scoring=scoring)
                if saved and saved.exists():
                    st.success(f"Saved: {saved}")
                else:
                    st.error("Could not auto-fetch. You can manually download and place a CSV under data/local/")
    with colB:
        if st.button("Ingest (ADP + Sleeper + RSS + Local)"):
            with st.status("Ingesting sources…", expanded=True):
                run_ingest(target_year=int(season))
                st.success("Ingestion complete.")

    if st.button("Rebuild Vector Index"):
        with st.status("Building embeddings & index…", expanded=True):
            reset_index()
            n = build_index()
            st.write(f"Indexed {n} chunks.")

    st.markdown("---")
    st.subheader("Config")
    model = os.getenv("RAG_MODEL", "local-sbert")
    st.caption(f"Retrieval embedder: **SentenceTransformers (all-MiniLM-L6-v2)**")
    st.caption(f"Answer model: **{model}** (if used by your code)")

# -----------------------------------------------------------------------------
# Small UI helpers
# -----------------------------------------------------------------------------
def _badge(text: str):
    st.markdown(
        f"<span style='background:#EEF2FF;color:#3730A3;padding:2px 8px;border-radius:999px;"
        f"font-size:12px;display:inline-block;margin-right:6px'>{text}</span>",
        unsafe_allow_html=True,
    )

def _row(label: str, value: str):
    if value:
        st.markdown(
            f"<div style='font-size:13px;line-height:1.25'><b>{label}:</b> {value}</div>",
            unsafe_allow_html=True,
        )

def classify_source(meta: Dict[str, Any]) -> str:
    sk = str(meta.get("source_kind", "") or "")
    if sk == "fantasypros_adp":
        return "FantasyPros ADP"
    if sk == "sleeper_players":
        return "Sleeper Players"
    if sk == "news":
        return "News"
    if sk == "other":
        # try to infer
        src = str(meta.get("source") or "")
        if src.startswith("local_"):
            return "Local Files"
        if src.startswith("fantasypros_adp::"):
            return "FantasyPros ADP"
        if src == "sleeper_players":
            return "Sleeper Players"
    return "Other"

def render_hit(i: int, h: Dict[str, Any]):
    meta = h.get("meta", {}) or {}
    src_kind = classify_source(meta)
    score = h.get("score")
    score_str = f"{score:.3f}" if isinstance(score, (int, float)) else "n/a"

    with st.container(border=True):
        cols = st.columns([0.75, 0.25])
        with cols[0]:
            st.markdown(f"**[{i}] {src_kind}**")
        with cols[1]:
            st.caption(f"similarity: {score_str}")

        # Badges
        if src_kind == "News":
            _badge("News")
        elif src_kind == "FantasyPros ADP":
            _badge("ADP")
            _badge("FantasyPros")
        elif src_kind == "Sleeper Players":
            _badge("Player")
        elif src_kind == "Local Files":
            _badge("Local")
        else:
            _badge(src_kind)

        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

        # Body by kind
        if src_kind == "News":
            title = meta.get("title", "")
            published = meta.get("published", "")
            link = meta.get("link", "")
            if title:
                st.markdown(f"**{title}**")
            st.write(h.get("text", ""))

            if published:
                # Try formatting RFC822 -> nice date
                try:
                    dt = datetime.strptime(published, "%a, %d %b %Y %H:%M:%S %Z")
                    st.caption(dt.strftime("%b %d, %Y %H:%M %Z"))
                except Exception:
                    st.caption(published)
            if link:
                st.link_button("Read article ↗", link, use_container_width=False)

        elif src_kind == "FantasyPros ADP":
            player = meta.get("player") or ""
            adp = meta.get("adp_formatted") or meta.get("adp") or ""
            team = meta.get("team") or ""
            pos  = meta.get("pos") or ""
            bye  = meta.get("bye") or ""
            rank = meta.get("rank_num") or meta.get("rank") or ""
            st.markdown(f"**{player}**")
            _row("Rank", str(rank) if rank else "—")
            _row("ADP", str(adp) if adp else "—")
            _row("Team", team or "—")
            _row("Position", pos or "—")
            if bye:
                _row("Bye", str(bye))
            st.caption(h.get("text", "")[:260] + ("…" if len(h.get("text","")) > 260 else ""))

        elif src_kind == "Sleeper Players":
            name = meta.get("name") or ""
            team = meta.get("team") or ""
            pos = meta.get("position") or ""
            st.markdown(f"**{name}**")
            _row("Team", team or "—")
            _row("Position", pos or "—")
            st.caption(h.get("text", "")[:260] + ("…" if len(h.get("text","")) > 260 else ""))

        else:
            st.write(h.get("text", ""))
            maybe_link = meta.get("source")
            if isinstance(maybe_link, str) and maybe_link.startswith("http"):
                st.link_button("Open Source ↗", maybe_link, use_container_width=False)

# -----------------------------------------------------------------------------
# Smart-K heuristic (for retrieval size)
# -----------------------------------------------------------------------------
def choose_smart_k(query: str, min_k: int = 3, max_k: int = 12, default_k: int = 8) -> int:
    q = (query or "").lower()
    tokens = len(q.split())
    listy_signals = [
        "who are", "top", "best", "sleepers", "risers", "fallers", "targets",
        "rank", "rankings", "late round", "after round", "value", "values", "breakouts"
    ]
    precise_signals = [
        "adp of", "what is", "show me the adp", "compare", "vs", "versus", "projection", "injury status"
    ]
    player_like = any(n in q for n in [",", " and ", " jr", " sr"]) or sum(1 for w in q.split() if w.istitle()) >= 2

    score = 0
    if any(s in q for s in listy_signals):
        score += 2
    if any(s in q for s in precise_signals) or player_like:
        score -= 1
    if tokens >= 14:
        score += 2
    elif tokens <= 6:
        score -= 1
    if " and " in q or "," in q:
        score += 1

    k = default_k + 2 * score
    return max(min_k, min(max_k, k))

# -----------------------------------------------------------------------------
# Main UI
# -----------------------------------------------------------------------------
st.markdown("**Ask a question** (e.g., _'Who are the top 10 WRs in a 12-team PPR?'_)")
query = st.text_input("Your question", value="Who are the top 10 WRs in PPR?")

smart_k_on = st.checkbox("Smart-K (auto-tune results count)", value=True)
k_manual = st.slider("Top-K (manual override when Smart-K is off)", min_value=3, max_value=12, value=8)
use_source_aware = st.checkbox("Use source-aware retrieval (ADP-only for position + top-N)", value=True)

def effective_k() -> int:
    return choose_smart_k(query) if smart_k_on else k_manual

source_filters = st.multiselect(
    "Filter sources to display",
    options=["News", "FantasyPros ADP", "Sleeper ADP", "Sleeper Players", "Local Files", "Other"],
    default=["FantasyPros ADP", "News", "Sleeper Players", "Local Files"],
)

col1, col2 = st.columns([1, 1])

with col1:
    if st.button("Search"):
        if not Path("data/ingested.json").exists():
            st.error("No ingested data yet. Click 'Ingest' in the sidebar first.")
        else:
            _ensure_index_built("data/ingested.json")
            k_used = effective_k()
            hits = smart_retrieve(query, k=k_used) if use_source_aware else retrieve(query, k=k_used)
            st.session_state["hits"] = hits
            st.session_state["k_used"] = k_used
            st.session_state["source_aware"] = use_source_aware
            st.success(f"Retrieved {len(hits)} contexts (K={k_used}, {'source-aware' if use_source_aware else 'vanilla'}).")

with col2:
    if st.button("Answer"):
        hits = st.session_state.get("hits", [])
        if not hits:
            st.error("No contexts yet. Click 'Search' first.")
        else:
            with st.spinner("Generating…"):
                ans = generate_answer(query, hits)  # returns a string
            st.markdown("### Answer")
            st.write(ans)

# -----------------------------------------------------------------------------
# Render results as clean cards
# -----------------------------------------------------------------------------
st.markdown("### Retrieved Context")
if "k_used" in st.session_state:
    st.caption(
        f"Using K = {st.session_state['k_used']} "
        f"({'Smart-K' if smart_k_on else 'Manual'}; "
        f"{'Source-aware' if st.session_state.get('source_aware') else 'Vanilla'})"
    )

hits: List[Dict[str, Any]] = st.session_state.get("hits", [])
hits_to_show = (
    [h for h in hits if classify_source(h.get("meta", {})) in source_filters]
    if hits else []
)

if not hits_to_show and hits:
    st.info("No results match your display filters. Try adding more sources above.")
elif not hits_to_show:
    st.caption("Run a search to see retrieved contexts here.")
else:
    for i, h in enumerate(hits_to_show, start=1):
        render_hit(i, h)
