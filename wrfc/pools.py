"""Build the shared candidate passage pool for each claim.

A pool holds:
  - pubhealth : chunks of the PUBHEALTH fact-check article (main_text), verdict sentences scrubbed
  - web       : chunks of the top-N retrieved web pages (fact-checkers excluded)
  - snippets  : the search API's own snippets for those pages, in API rank order (baseline)
Two controlled pools are derived from it without new searches (see build_extra):
  - pubhealth_hard, combined_gold

Every passage is a dict {"pid", "source", "url", "domain", "date", "text"}; "pid" is a unique id
such as "pub-3" (4th article passage), "web-2-7" (8th passage of the 3rd web page) or
"neg-<claim_id>-1" (a passage of another claim's article).

Pools are built once per claim and saved as JSON in cache/pools/ and cache/pools_extra/: every
ranking method later reads the same files, so methods differ only in which passages they pick.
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

POOL_DIR = CACHE_DIR / "pools"  # one JSON file per claim: cache/pools/<claim_id>.json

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
    """Cut a text into overlapping windows of `words` words, one starting every `stride` words.

    With the defaults (150 / 120), a 400-word text gives passages covering words 0-149, 120-269
    and 240-389, plus 360-399 (40 words, kept because it is >= MIN_CHUNK_WORDS). A text shorter
    than MIN_CHUNK_WORDS gives no passage at all.
    """
    toks = text.split()
    if len(toks) < MIN_CHUNK_WORDS:
        return []
    chunks = []
    for start in range(0, len(toks), stride):
        piece = toks[start:start + words]
        if len(piece) < MIN_CHUNK_WORDS and chunks:  # drop a too-short tail
            break
        chunks.append(" ".join(piece))
        if start + words >= len(toks) or len(chunks) >= max_chunks:  # end of text, or page cap
            break
    return chunks


def scrub_verdicts(text: str) -> str:
    """Remove every sentence matching VERDICT_RE (e.g. "We rate this claim False.")."""
    # Split after ., ! or ? followed by whitespace: a simple sentence splitter, good enough here.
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
    # Round robin: result 1 of every query, then result 2 of every query, ... so that each query
    # contributes pages, then keep the first n_pages unique URLs.
    results = _round_robin([search_web(q) for q in queries])[:n_pages]
    pages = fetch_pages([r["link"] for r in results])
    passages, snippets = [], []
    for rank, (res, page) in enumerate(zip(results, pages)):
        domain = urlparse(res["link"]).netloc
        date = page.get("date") or res.get("date") or None  # page date, else Google's date
        # The snippet is the short extract Google shows under the result: used by the baseline.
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
    """Build (or load from cache) the pool of one claim: queries, article passages, web passages.

    `row` is one row of the sample (claim_id, claim, main_text, date_published, ...).
    refresh=True rebuilds it, which costs new LLM calls and Serper credits for uncached queries.
    """
    path = POOL_DIR / f"{row['claim_id']}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    queries = generate_queries(row["claim"])   # step 1: the LLM writes the search queries
    web, snippets = web_passages(queries)      # steps 2-3: search, download, chunk
    # The claim's own fact-check article, verdict sentences removed, cut the same way as web pages.
    pub = [{"pid": f"pub-{j}", "source": "pubhealth", "url": None, "domain": "pubhealth",
            "date": row.get("date_published"), "text": c}
           for j, c in enumerate(chunk_text(scrub_verdicts(str(row["main_text"]))))]
    pool = {"claim_id": row["claim_id"], "claim": row["claim"], "queries": queries,
            "pubhealth": pub, "web": web, "snippets": snippets}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pool))
    return pool


def load_pool(claim_id: str) -> dict:
    """Read a pool saved by build_pool."""
    return json.loads((POOL_DIR / f"{claim_id}.json").read_text())


# --- Controlled pools: a gold paragraph among negatives ----------------------------------
# gold          : the chunk of the claim's own article most similar to the expert explanation
# pubhealth_hard: the whole own article + chunks of random other health articles, padded to the
#                 size of the claim's web pool, so retrieval is as hard as on the web
# combined_gold : the gold chunk + the claim's web passages + random other-article chunks (as
#                 many as the own article's non-gold chunks: same size as the old combined pool)
EXTRA_DIR = CACHE_DIR / "pools_extra"
NEG_CHUNKS_PER_ARTICLE = 3  # at most 3 passages per other article, so the negatives are varied


@lru_cache(None)
def _negative_articles() -> list[tuple[str, str]]:
    """(claim_id, main_text) of every usable health article in PUBHEALTH."""
    df = pd.read_csv(CLEANED_DATASET_PATH, sep="\t", dtype={"claim_id": str})
    df = df[df["subjects"].fillna("").str.contains(HEALTH_SUBJECTS)]
    df = df[df["main_text"].fillna("").str.split().str.len() >= 80]
    return list(zip(df["claim_id"], df["main_text"]))


def _negatives(claim_id: str, n: int) -> list[dict]:
    """Return `n` negative passages for a claim: passages from *other* claims' articles.

    Articles are visited in a random order seeded by the claim id, so each claim gets its own
    negatives, always the same ones from run to run.
    """
    rng = random.Random(f"neg-{claim_id}-{SEED}")
    arts = [a for a in _negative_articles() if a[0] != claim_id]  # never the claim's own article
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
    """Return the pid of the gold paragraph: the claim's article passage closest to the
    journalist's explanation (cosine similarity of bge-small embeddings)."""
    from .rankers import embed
    if not pool["pubhealth"]:
        return None
    e = embed([str(explanation)])[0]
    # Embeddings are normalised, so the dot product is the cosine similarity.
    sims = embed([p["text"] for p in pool["pubhealth"]]) @ e
    return pool["pubhealth"][int(np.argmax(sims))]["pid"]


def build_extra(row, pool: dict, refresh: bool = False) -> dict:
    """Prepare the controlled pools of one claim: the gold paragraph id, the negative passages,
    and how many negatives each controlled pool needs. No search is involved."""
    path = EXTRA_DIR / f"{row['claim_id']}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    # pubhealth_hard: article (A passages) + n_hard negatives = size of the web pool (W).
    n_hard = max(0, len(pool["web"]) - len(pool["pubhealth"]))
    # combined_gold: gold (1) + web (W) + n_comb negatives = A + W, the size of the combined pool.
    n_comb = max(0, len(pool["pubhealth"]) - 1)
    extra = {"gold_pid": gold_chunk(pool, row["explanation"]),
             "negatives": _negatives(row["claim_id"], max(n_hard, n_comb)),
             "n_hard": n_hard, "n_comb": n_comb}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(extra))
    return extra


def load_extra(claim_id: str) -> dict:
    """Read the controlled-pool data saved by build_extra."""
    path = EXTRA_DIR / f"{claim_id}.json"
    if not path.exists():
        raise SystemExit("Controlled pools missing: run `python main.py pools` first.")
    return json.loads(path.read_text())


def _shuffled(passages: list[dict], key: str) -> list[dict]:
    """Shuffle with a fixed seed: hides where the article passages are, reproducibly."""
    out = list(passages)
    random.Random(key).shuffle(out)
    return out


def pool_passages(pool: dict, which: str) -> list[dict]:
    """Return the candidate passages of the named evidence pool for one claim.

    which: "pubhealth" (own article), "web", "combined" (article + web), "pubhealth_hard"
    (article + negatives) or "combined_gold" (gold paragraph + web + negatives).
    """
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
