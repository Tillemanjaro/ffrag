# ingest.py
import os, re, json, uuid
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd
import feedparser
import requests

DATA_DIR = Path("data")
LOCAL_DIR = DATA_DIR / "local"
LOCAL_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------
# Helpers
# ------------------------
def _mk_doc_id(prefix: str, slug: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", slug)[:120]
    return f"{prefix}::{safe}"

def _save_json(docs: List[Dict[str, Any]], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(docs, indent=2), encoding="utf-8")

# ------------------------
# FantasyPros ADP
# ------------------------
def download_fantasypros_adp_csv(season: int = 2025, scoring: str = "PPR") -> Path:
    scoring = scoring.upper()
    url = f"https://www.fantasypros.com/nfl/adp/overall-{scoring.lower()}.php"
    out = LOCAL_DIR / f"fantasypros-adp-{season}-{scoring}.csv"
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        tables = pd.read_html(resp.text)
        if not tables:
            return None
        df = tables[0]
        df.to_csv(out, index=False)
        print(f"[FP] Saved parsed ADP CSV -> {out}")
        return out
    except Exception as e:
        print("[FP] Failed to fetch ADP:", e)
        return None

def _build_fp_docs_from_df(df: pd.DataFrame, season: int, scoring: str, src_name: str) -> List[Dict[str, Any]]:
    docs: List[Dict[str, Any]] = []
    if "player" not in df.columns and "Player" in df.columns:
        df = df.rename(columns={"Player": "player"})
    if "player" not in df.columns:
        return docs

    def _safe_str(x):
        return str(x).strip() if isinstance(x, str) else ("" if x is None or (isinstance(x, float) and pd.isna(x)) else str(x))

    def _safe_float(x):
        try:
            return float(x)
        except Exception:
            return None

    def _norm_pos(x: str) -> str:
        x = _safe_str(x).upper().strip()
        if not x:
            return ""
        for tag in ["QB", "RB", "WR", "TE", "K", "DST", "DEF", "FLEX"]:
            if tag in x:
                return tag
        return x.split("/")[0].split(",")[0].strip()

    for _, r in df.iterrows():
        player = _safe_str(r.get("player"))
        if not player:
            continue
        team = _safe_str(r.get("team")) or _safe_str(r.get("Team"))
        pos  = _norm_pos(r.get("pos") or r.get("POS"))
        bye  = _safe_str(r.get("bye") or r.get("Bye"))
        adp_num = _safe_float(r.get("adp") or r.get("AVG"))

        # rank handling
        rank_raw = r.get("rank") or r.get("Rank")
        rank_str = _safe_str(rank_raw)
        try:
            rank_num = int(float(rank_raw)) if rank_raw not in (None, "", "nan") else None
        except Exception:
            rank_num = None

        adp_fmt = f"{adp_num:.1f}" if isinstance(adp_num, float) else _safe_str(r.get("adp") or r.get("AVG"))
        snippet = f"{player} — {pos or '—'} {team or ''} | ADP: {adp_fmt or '—'} | Season {season} {scoring}"

        slug = f"{season}-{scoring}-{player}-{team}-{pos}"
        doc_id = _mk_doc_id("fantasypros_adp", slug)
        src_label = f"fantasypros_adp::{src_name}"

        meta: Dict[str, Any] = {
            "source": src_label,
            "source_kind": "fantasypros_adp",
            "player": player,
            "team": team,
            "pos": pos,
            "bye": bye,
            "adp": adp_num if adp_num is not None else adp_fmt,
            "adp_formatted": adp_fmt,
            "rank": rank_str,
            "season": int(season),
            "scoring": scoring,
        }
        if rank_num is not None:
            meta["rank_num"] = rank_num

        docs.append({
            "id": doc_id,
            "text": snippet,
            "source": src_label,
            "meta": meta,
        })
    return docs

def ingest_fantasypros_adp(season: int = 2025, scoring: str = "PPR") -> List[Dict[str, Any]]:
    docs: List[Dict[str, Any]] = []
    for csvf in LOCAL_DIR.glob("fantasypros*.csv"):
        try:
            df = pd.read_csv(csvf, engine="python", on_bad_lines="skip")
            docs.extend(_build_fp_docs_from_df(df, season, scoring, src_name=csvf.name))
            print(f"[FP] {csvf.name}: added {len(docs)} rows.")
        except Exception as e:
            print(f"[FP] Failed on {csvf}: {e}")
    return docs

# ------------------------
# Sleeper players
# ------------------------
def ingest_sleeper_players() -> List[Dict[str, Any]]:
    url = "https://api.sleeper.app/v1/players/nfl"
    try:
        resp = requests.get(url, timeout=15)
        data = resp.json()
    except Exception as e:
        print("[Sleeper] Failed:", e)
        return []

    docs: List[Dict[str, Any]] = []
    for pid, p in data.items():
        if not p.get("active"):
            continue
        name = p.get("full_name") or p.get("first_name", "") + " " + p.get("last_name", "")
        team = p.get("team") or ""
        pos  = p.get("position") or ""
        text = f"Player card: {name}. Team: {team}. Position: {pos}. Height: {p.get('height','?')}. Weight: {p.get('weight','?')}."
        doc_id = _mk_doc_id("sleeper_players", pid)
        meta = {
            "source": "sleeper_players",
            "player_id": pid,
            "name": name,
            "team": team,
            "position": pos,
            "active": True,
        }
        docs.append({"id": doc_id, "text": text, "source": "sleeper_players", "meta": meta})
    print(f"[Sleeper] Built {len(docs)} ACTIVE player docs.")
    return docs

# ------------------------
# RSS News
# ------------------------
RSS_FEEDS = [
    "https://www.espn.com/espn/rss/nfl/news",
    "https://www.fantasypros.com/rss/nfl.xml",
    "https://www.rotowire.com/rss/news.php?sport=NFL",
]

def ingest_rss() -> List[Dict[str, Any]]:
    docs: List[Dict[str, Any]] = []
    for feed_url in RSS_FEEDS:
        try:
            feed = feedparser.parse(feed_url)
            for e in feed.entries[:50]:
                title = e.get("title", "")
                summary = e.get("summary", "")
                link = e.get("link", "")
                published = e.get("published", "")
                text = f"{title} — {summary}"
                slug = link or title or str(uuid.uuid4())
                doc_id = _mk_doc_id("rss", slug)
                meta = {
                    "source": feed_url,
                    "title": title,
                    "link": link,
                    "published": published,
                }
                docs.append({"id": doc_id, "text": text, "source": feed_url, "meta": meta})
        except Exception as e:
            print(f"[RSS] Failed {feed_url}: {e}")
    print(f"[RSS] Built {len(docs)} news docs.")
    return docs

# ------------------------
# Entry point
# ------------------------
def run_ingest(target_year: int = 2025):
    docs: List[Dict[str, Any]] = []
    docs.extend(ingest_fantasypros_adp(target_year))
    docs.extend(ingest_sleeper_players())
    docs.extend(ingest_rss())

    out = DATA_DIR / "ingested.json"
    _save_json(docs, out)
    print(f"Wrote {len(docs)} docs -> {out}")

if __name__ == "__main__":
    run_ingest()
