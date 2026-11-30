"""Build the shared candidate passage pool for each claim.

A pool holds:
  - pubhealth : chunks of the PUBHEALTH fact-check article (main_text), verdict sentences scrubbed
  - web       : chunks of the top-N retrieved web pages (fact-checkers excluded)
  - snippets  : the search API's own snippets for those pages, in API rank order (baseline)
"""
import json
import re
from urllib.parse import urlparse

from .config import (CACHE_DIR, CHUNK_STRIDE, CHUNK_WORDS, MAX_CHUNKS_PER_PAGE,
                     MIN_CHUNK_WORDS, N_PAGES)
from .fetch import fetch_pages
from .search import generate_queries, search_web

POOL_DIR = CACHE_DIR / "pools"

# Sentences that state the fact-checker's verdict outright: removed from PUBHEALTH text so the
# verifier must reason from the content rather than copy a rating.
VERDICT_RE = re.compile(
    r"\b(we rate|we rated|rated (it|this|the claim)|rating:|our ruling|pants on fire|"
    r"mostly (true|false)|half[- ]true|this claim is (true|false)|"
    r"(is|was|are) (false|true|unproven|a mixture)\b\.?$)",
    re.I,
)


def chunk_text(text: str, words: int = CHUNK_WORDS, stride: int = CHUNK_STRIDE,
               max_chunks: int = MAX_CHUNKS_PER_PAGE) -> list[str]:
    toks = text.split()
    if len(toks) < MIN_CHUNK_WORDS:
        return []
    chunks = []
    for start in range(0, len(toks), stride):
        piece = toks[start:start + words]
        if len(piece) < MIN_CHUNK_WORDS and chunks:
            break
        chunks.append(" ".join(piece))
        if start + words >= len(toks) or len(chunks) >= max_chunks:
            break
    return chunks


def scrub_verdicts(text: str) -> str:
    sents = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(s for s in sents if not VERDICT_RE.search(s))


def _round_robin(result_lists: list[list[dict]]) -> list[dict]:
    """Interleave ranked lists from several queries, dropping duplicate URLs."""
    seen, merged = set(), []
    for i in range(max((len(r) for r in result_lists), default=0)):
        for res in result_lists:
            if i < len(res) and res[i]["link"] not in seen:
                seen.add(res[i]["link"])
                merged.append(res[i])
    return merged


def web_passages(queries: list[str], n_pages: int = N_PAGES, tag: str = "web") -> tuple[list, list]:
    """Search each query, fetch the top-N unique pages, chunk them. Returns (passages, snippets)."""
    results = _round_robin([search_web(q) for q in queries])[:n_pages]
    pages = fetch_pages([r["link"] for r in results])
    passages, snippets = [], []
    for rank, (res, page) in enumerate(zip(results, pages)):
        domain = urlparse(res["link"]).netloc
        date = page.get("date") or res.get("date") or None
        snippet_text = f"{res['title']}. {res['snippet']}".strip()
        snippets.append({"pid": f"{tag}-snip{rank}", "source": f"{tag}_snippet", "url": res["link"],
                         "domain": domain, "date": date, "text": snippet_text})
        chunks = chunk_text(page.get("text") or "")
        if not chunks:  # page unreachable / unparsable: keep the snippet so the page still counts
            chunks = [snippet_text]
        for j, c in enumerate(chunks):
            passages.append({"pid": f"{tag}-{rank}-{j}", "source": tag, "url": res["link"],
                             "domain": domain, "date": date, "text": c})
    return passages, snippets


def build_pool(row, refresh: bool = False) -> dict:
    path = POOL_DIR / f"{row['claim_id']}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    queries = generate_queries(row["claim"])
    web, snippets = web_passages(queries)
    pub = [{"pid": f"pub-{j}", "source": "pubhealth", "url": None, "domain": "pubhealth",
            "date": row.get("date_published"), "text": c}
           for j, c in enumerate(chunk_text(scrub_verdicts(str(row["main_text"]))))]
    pool = {"claim_id": row["claim_id"], "claim": row["claim"], "queries": queries,
            "pubhealth": pub, "web": web, "snippets": snippets}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pool))
    return pool


def load_pool(claim_id: str) -> dict:
    return json.loads((POOL_DIR / f"{claim_id}.json").read_text())


def pool_passages(pool: dict, which: str) -> list[dict]:
    if which == "pubhealth":
        return pool["pubhealth"]
    if which == "web":
        return pool["web"]
    if which == "combined":
        return pool["pubhealth"] + pool["web"]
    raise ValueError(which)
