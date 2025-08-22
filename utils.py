import time
import json
import re
from pathlib import Path
from typing import List, Dict, Any

CACHE_TTL = 60 * 60  # 1 hour

def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p

def safe_filename(name: str, maxlen: int = 180) -> str:
    """
    Windows-safe filename:
    - Replace chars not in [A-Za-z0-9._-] with '_'
    - Collapse runs of '_' and trim ends
    - Truncate to maxlen
    """
    s = re.sub(r'[^A-Za-z0-9._-]+', '_', name)
    s = re.sub(r'_+', '_', s).strip(' ._')
    if not s:
        s = "file"
    if len(s) > maxlen:
        s = s[:maxlen].rstrip(' ._')
    return s

def get_json_cached(url: str, cache_path: Path, ttl: int = CACHE_TTL) -> Dict[str, Any] | List[Any]:
    import requests
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < ttl:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    data = r.json()
    cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data

def get_rss_cached(feed_url: str, cache_path: Path, ttl: int = CACHE_TTL) -> Dict[str, Any]:
    """
    Parse an RSS/Atom feed and cache a compact JSON representation.
    """
    import feedparser
    cache_path = cache_path.with_name(safe_filename(cache_path.name))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < ttl:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    feed = feedparser.parse(feed_url)
    entries = []
    for e in feed.entries:
        entries.append({
            "title": e.get("title", ""),
            "summary": e.get("summary", ""),
            "link": e.get("link", ""),
            "published": e.get("published", ""),
        })
    payload = {"source": feed_url, "entries": entries}
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> List[str]:
    sents = text.replace("\n", " ").split(". ")
    chunks, cur = [], ""
    for s in sents:
        if len(cur) + len(s) + 1 < chunk_size:
            cur += (s + ". ")
        else:
            if cur.strip():
                chunks.append(cur.strip())
            cur = s + ". "
    if cur.strip():
        chunks.append(cur.strip())
    if overlap and len(chunks) > 1:
        out = []
        for i, c in enumerate(chunks):
            if i == 0:
                out.append(c)
            else:
                prev_tail = chunks[i-1][-overlap:]
                out.append((prev_tail + " " + c).strip())
        return out
    return chunks
