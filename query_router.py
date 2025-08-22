# query_router.py
from __future__ import annotations
import os, json, re
from typing import Optional, Literal, Dict, Any

# Backends:
#  - OPENAI: set OPENAI_API_KEY and ROUTER_MODEL (default gpt-4o-mini / gpt-3.5+ okay)
#  - OLLAMA: set ROUTER_BACKEND=ollama and ROUTER_MODEL (e.g., gpt-oss:20b, llama3)
#  - If neither is available, we fall back to regex-only heuristics.

BACKEND: Literal["openai", "ollama", "none"] = os.getenv("ROUTER_BACKEND", "").strip().lower() or (
    "openai" if os.getenv("OPENAI_API_KEY") else ("ollama" if os.getenv("OLLAMA_HOST") or os.getenv("OLLAMA_MODE") else "none")
)
ROUTER_MODEL = os.getenv("ROUTER_MODEL", "gpt-4o-mini").strip()  # for OpenAI
OLLAMA_MODEL = os.getenv("ROUTER_MODEL", "gpt-oss:20b").strip()  # for Ollama

def _regex_guess(q: str) -> Dict[str, Any]:
    """Very light heuristics if LLM unavailable."""
    ql = q.lower()
    # position
    pos = None
    for p in ["qb", "rb", "wr", "te", "dst", "k"]:
        if re.search(rf"\b{p}s?\b", ql):
            pos = p.upper()
            break

    # top-N
    m = re.search(r"\btop\s+(\d+)", ql)
    top_n = int(m.group(1)) if m else None

    # draft pick + league size
    pick = None
    league = None
    m = re.search(r"(\d+)(st|nd|rd|th)?\s+pick", ql)
    if m: pick = int(m.group(1))
    m2 = re.search(r"(\d+)\s*(team|man)", ql)
    if m2: league = int(m2.group(1))

    # scoring
    scoring = None
    if "ppr" in ql: scoring = "PPR"
    elif "half" in ql: scoring = "HALF"
    elif "standard" in ql or "std" in ql: scoring = "STD"

    return {
        "intent": "list" if top_n else ("pick_recommendation" if pick else "lookup"),
        "position": pos,
        "top_n": top_n,
        "draft_pick": pick,
        "league_size": league,
        "round_number": 1 if pick else None,
        "scoring": scoring,
        "include_news": any(s in ql for s in ["news", "injury", "questionable", "status", "breaking"]),
        "time_window_days": 14 if "recent" in ql or "latest" in ql else None,
        "raw": q,
        "backend": "regex",
    }

def _openai_call(prompt: str) -> Optional[Dict[str, Any]]:
    try:
        from openai import OpenAI
        client = OpenAI()
        resp = client.chat.completions.create(
            model=ROUTER_MODEL,
            messages=[
                {"role": "system", "content": "Extract structured fantasy-football retrieval intent as strict JSON."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content
        return json.loads(content)
    except Exception:
        return None

def _ollama_call(prompt: str) -> Optional[Dict[str, Any]]:
    try:
        import ollama  # pip install ollama
        resp = ollama.chat(model=OLLAMA_MODEL, messages=[
            {"role": "system", "content": "Extract structured fantasy-football retrieval intent as strict JSON."},
            {"role": "user", "content": prompt},
        ])
        txt = resp["message"]["content"]
        # Try to extract JSON from response
        m = re.search(r"\{.*\}", txt, re.S)
        return json.loads(m.group(0)) if m else None
    except Exception:
        return None

_SCHEMA_STR = """\
Return ONLY JSON with these keys:
{
  "intent": "list" | "pick_recommendation" | "lookup",  // pick_recommendation = draft slot advice
  "position": "QB" | "RB" | "WR" | "TE" | "DST" | "K" | null,
  "top_n": number | null,
  "draft_pick": number | null,      // user's pick number in round 1 if present
  "league_size": number | null,     // e.g., 10, 12, 14 if specified
  "round_number": number | null,    // if user asked for 'round 5 sleepers', etc.
  "scoring": "PPR" | "HALF" | "STD" | null,
  "include_news": boolean,          // user cares about injuries / recent news
  "time_window_days": number | null // e.g., 'last week'
}"""

def interpret_query(query: str) -> Dict[str, Any]:
    """Main entry: use LLM if available, else regex."""
    prompt = f"""
Question: {query}

{_SCHEMA_STR}
"""
    if BACKEND == "openai":
        out = _openai_call(prompt)
        if out: 
            out["backend"] = "openai"
            out["raw"] = query
            return out
    elif BACKEND == "ollama":
        out = _ollama_call(prompt)
        if out:
            out["backend"] = "ollama"
            out["raw"] = query
            return out

    # fallback
    return _regex_guess(query)
