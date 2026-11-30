"""Serper.dev web search (cached) with fact-checker blacklisting, and LLM query generation."""
import hashlib
import json
from urllib.parse import urlparse

import httpx

from .config import (BLACKLIST, CACHE_DIR, N_QUERIES, PUBHEALTH_SOURCES,
                     RESULTS_PER_QUERY, serper_key)
from .llm import chat_json

SITE_EXCLUSIONS = " ".join(f"-site:{d}" for d in PUBHEALTH_SOURCES)


def is_blacklisted(url: str) -> bool:
    host = urlparse(url).netloc.lower().split(":")[0]
    return any(host == d or host.endswith("." + d) for d in BLACKLIST)


def search_web(query: str, num: int = RESULTS_PER_QUERY) -> list[dict]:
    """Organic Serper results for `query`, fact-checkers removed. Cached per query."""
    full_query = f"{query} {SITE_EXCLUSIONS}"
    key = hashlib.sha256(f"{full_query}|{num}".encode()).hexdigest()
    path = CACHE_DIR / "search" / f"{key}.json"
    if path.exists():
        data = json.loads(path.read_text())
    else:
        resp = httpx.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": serper_key(), "Content-Type": "application/json"},
            json={"q": full_query, "gl": "us", "hl": "en", "num": num, "autocorrect": False},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        data["_query"] = full_query
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    results = []
    for r in data.get("organic", []):
        if not r.get("link") or is_blacklisted(r["link"]):
            continue
        results.append({k: r.get(k, "") for k in ("title", "link", "snippet", "date", "position")})
    return results


QUERY_SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"},
                               "minItems": N_QUERIES, "maxItems": N_QUERIES}},
    "required": ["queries"],
}


def generate_queries(claim: str, n: int = N_QUERIES) -> list[str]:
    prompt = (
        f"Health claim: \"{claim}\"\n\n"
        f"Write {n} short, diverse web search queries (keywords, max 10 words each) that would "
        "retrieve scientific, medical or news evidence needed to check whether this claim is true. "
        "Cover the key entities and the specific assertion. Do NOT use words such as 'fact check', "
        "'hoax', 'myth', 'debunked' or 'true or false'.\n"
        'Answer as JSON: {"queries": [...]}'
    )
    out = chat_json(prompt, QUERY_SCHEMA, namespace="queries")
    qs = [q.strip() for q in out.get("queries", []) if isinstance(q, str) and q.strip()]
    return qs[:n] or [claim]
