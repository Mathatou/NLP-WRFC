"""Serper.dev web search (cached) with fact-checker blacklisting, and LLM query generation.

Step 1 of the pipeline: the LLM turns a claim into a few search queries (`generate_queries`), and
each query is sent to Google through the Serper.dev API (`search_web`). Fact-checking sites are
removed so that the verifier never receives a ready-made verdict.
"""
import hashlib
import json
from urllib.parse import urlparse

import httpx

from .config import (BLACKLIST, CACHE_DIR, N_QUERIES, PUBHEALTH_SOURCES,
                     RESULTS_PER_QUERY, serper_key)
from .llm import chat_json

# Appended to every query, e.g. "... -site:snopes.com -site:politifact.com ...": Google then never
# returns pages from these domains.
SITE_EXCLUSIONS = " ".join(f"-site:{d}" for d in PUBHEALTH_SOURCES)


def is_blacklisted(url: str) -> bool:
    """True if the URL's host is a blacklisted domain or one of its sub-domains."""
    host = urlparse(url).netloc.lower().split(":")[0]  # "www.snopes.com:443" -> "www.snopes.com"
    return any(host == d or host.endswith("." + d) for d in BLACKLIST)


def search_web(query: str, num: int = RESULTS_PER_QUERY) -> list[dict]:
    """Organic Serper results for `query`, fact-checkers removed. Cached per query.

    Returns a list of {"title", "link", "snippet", "date", "position"} in Google's order.
    Each new query costs one Serper credit; cached queries cost nothing.
    """
    full_query = f"{query} {SITE_EXCLUSIONS}"
    key = hashlib.sha256(f"{full_query}|{num}".encode()).hexdigest()
    path = CACHE_DIR / "search" / f"{key}.json"
    if path.exists():
        data = json.loads(path.read_text())
    else:
        resp = httpx.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": serper_key(), "Content-Type": "application/json"},
            # gl/hl: US results in English; autocorrect off so the query is searched as written
            json={"q": full_query, "gl": "us", "hl": "en", "num": num, "autocorrect": False},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        data["_query"] = full_query  # keep the exact query in the cache file, for inspection
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    results = []
    # "organic" = the normal results, without ads, "people also ask", etc.
    for r in data.get("organic", []):
        # Second filter: also removes the EXTRA_FACTCHECKERS that are not in the query exclusions.
        if not r.get("link") or is_blacklisted(r["link"]):
            continue
        results.append({k: r.get(k, "") for k in ("title", "link", "snippet", "date", "position")})
    return results


# The LLM must answer with exactly N_QUERIES strings.
QUERY_SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"},
                               "minItems": N_QUERIES, "maxItems": N_QUERIES}},
    "required": ["queries"],
}


def generate_queries(claim: str, n: int = N_QUERIES) -> list[str]:
    """Ask the LLM for `n` keyword search queries for the claim.

    The prompt forbids words like "fact check" or "debunked", which would steer Google towards
    fact-checking pages. Falls back to the raw claim if the model returns nothing usable.
    """
    # Do not edit this prompt: it is part of the cache key, so any change regenerates the queries
    # and re-spends Serper credits on new searches.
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
