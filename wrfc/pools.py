"""Build the shared candidate passage pool for each claim.

A pool holds:
  - pubhealth : chunks of the PUBHEALTH fact-check article (main_text), verdict sentences scrubbed
  - web       : chunks of the top-N retrieved web pages (fact-checkers excluded)
  - snippets  : the search API's own snippets for those pages, in API rank order (baseline)
Two controlled pools are derived from it without new searches (see build_extra):
  - pubhealth_hard, combined_gold
"""
import json
import random
import re
from functools import lru_cache
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from .config import (CACHE_DIR, CHUNK_STRIDE, CHUNK_WORDS, CLEANED_DATASET_PATH,
                     MAX_CHUNKS_PER_PAGE, MIN_CHUNK_WORDS, N_PAGES, SEED)
from .data import HEALTH_SUBJECTS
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


# --- Controlled pools: a gold paragraph among negatives ----------------------------------
# gold          : the chunk of the claim's own article most similar to the expert explanation
# pubhealth_hard: the whole own article + chunks of random other health articles, padded to the
#                 size of the claim's web pool, so retrieval is as hard as on the web
# combined_gold : the gold chunk + the claim's web passages + random other-article chunks (as
#                 many as the own article's non-gold chunks: same size as the old combined pool)
EXTRA_DIR = CACHE_DIR / "pools_extra"
NEG_CHUNKS_PER_ARTICLE = 3


@lru_cache(None)
def _negative_articles() -> list[tuple[str, str]]:
    """(claim_id, main_text) of every usable health article in PUBHEALTH."""
    df = pd.read_csv(CLEANED_DATASET_PATH, sep="\t", dtype={"claim_id": str})
    df = df[df["subjects"].fillna("").str.contains(HEALTH_SUBJECTS)]
    df = df[df["main_text"].fillna("").str.split().str.len() >= 80]
    return list(zip(df["claim_id"], df["main_text"]))


def _negatives(claim_id: str, n: int) -> list[dict]:
    rng = random.Random(f"neg-{claim_id}-{SEED}")
    arts = [a for a in _negative_articles() if a[0] != claim_id]
    rng.shuffle(arts)
    out = []
    for cid, text in arts:
        if len(out) >= n:
            break
        chunks = chunk_text(scrub_verdicts(str(text)))
        for j in rng.sample(range(len(chunks)), min(NEG_CHUNKS_PER_ARTICLE, len(chunks))):
            out.append({"pid": f"neg-{cid}-{j}", "source": "negative", "url": None,
                        "domain": "pubhealth_other", "date": None, "text": chunks[j]})
    return out[:n]


def gold_chunk(pool: dict, explanation: str) -> str | None:
    from .rankers import embed
    if not pool["pubhealth"]:
        return None
    e = embed([str(explanation)])[0]
    sims = embed([p["text"] for p in pool["pubhealth"]]) @ e
    return pool["pubhealth"][int(np.argmax(sims))]["pid"]


def build_extra(row, pool: dict, refresh: bool = False) -> dict:
    path = EXTRA_DIR / f"{row['claim_id']}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    n_hard = max(0, len(pool["web"]) - len(pool["pubhealth"]))
    n_comb = max(0, len(pool["pubhealth"]) - 1)
    extra = {"gold_pid": gold_chunk(pool, row["explanation"]),
             "negatives": _negatives(row["claim_id"], max(n_hard, n_comb)),
             "n_hard": n_hard, "n_comb": n_comb}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(extra))
    return extra


def load_extra(claim_id: str) -> dict:
    path = EXTRA_DIR / f"{claim_id}.json"
    if not path.exists():
        raise SystemExit("Controlled pools missing: run `python main.py pools` first.")
    return json.loads(path.read_text())


def _shuffled(passages: list[dict], key: str) -> list[dict]:
    out = list(passages)
    random.Random(key).shuffle(out)
    return out


def pool_passages(pool: dict, which: str) -> list[dict]:
    if which == "pubhealth":
        return pool["pubhealth"]
    if which == "web":
        return pool["web"]
    if which == "combined":
        return pool["pubhealth"] + pool["web"]
    if which in ("pubhealth_hard", "combined_gold"):
        ex = load_extra(pool["claim_id"])
        if which == "pubhealth_hard":
            ps = pool["pubhealth"] + ex["negatives"][:ex["n_hard"]]
        else:
            gold = [p for p in pool["pubhealth"] if p["pid"] == ex["gold_pid"]]
            ps = gold + pool["web"] + ex["negatives"][:ex["n_comb"]]
        return _shuffled(ps, f"{which}-{pool['claim_id']}")
    raise ValueError(which)
