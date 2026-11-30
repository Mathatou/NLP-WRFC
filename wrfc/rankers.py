"""Passage ranking / selection methods. Each ranker: (claim, passages, k, **ctx) -> top-k passages."""
import random
import re
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from .config import CROSS_MODEL, DENSE_MODEL, DENSE_QUERY_PREFIX, TOP_K

_STOP = set("""a an and are as at be been but by for from has have he her his i if in into is it
its of on or our she so that the their them they this to was we were what when which who will
with you your not no do does did can could would should than then there these those also about
more most just only very""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


def _top(passages, scores, k):
    order = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return [dict(passages[i], score=float(scores[i])) for i in order]


# --- controls / baseline -----------------------------------------------------
def rank_random(claim, passages, k=TOP_K, claim_id="0", **_):
    rng = random.Random(f"{claim_id}-{len(passages)}")
    picks = rng.sample(range(len(passages)), min(k, len(passages)))
    return [dict(passages[i], score=0.0) for i in picks]


def rank_baseline(claim, passages, k=TOP_K, snippets=None, pool_name="combined", **_):
    """No reranking: the search API's own snippets for its top-k pages, in API order.
    On the PUBHEALTH-only pool there is no search API, so the lead paragraphs are used."""
    if pool_name == "pubhealth" or not snippets:
        return [dict(p, score=0.0) for p in passages[:k]]
    return [dict(s, score=0.0) for s in snippets[:k]]


# --- lexical ----------------------------------------------------------------------
def rank_bm25(claim, passages, k=TOP_K, **_):
    bm25 = BM25Okapi([tokenize(p["text"]) or ["_"] for p in passages])
    return _top(passages, bm25.get_scores(tokenize(claim)), k)


def rank_bm25_qe(claim, passages, k=TOP_K, queries=(), **_):
    """BM25 with LLM query rewriting: the claim expanded with the LLM-generated search queries."""
    bm25 = BM25Okapi([tokenize(p["text"]) or ["_"] for p in passages])
    q = tokenize(claim) + [t for qq in queries for t in tokenize(qq)]
    return _top(passages, bm25.get_scores(q), k)


# --- neural -------------------------------------------------------------------------
@lru_cache(None)
def _dense():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(DENSE_MODEL, device="cpu")


@lru_cache(None)
def _cross():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(CROSS_MODEL, device="cpu")


def embed(texts: list[str], query: bool = False) -> np.ndarray:
    if query:
        texts = [DENSE_QUERY_PREFIX + t for t in texts]
    return _dense().encode(texts, batch_size=64, normalize_embeddings=True,
                           show_progress_bar=False, convert_to_numpy=True)


def rank_dense(claim, passages, k=TOP_K, **_):
    q = embed([claim], query=True)[0]
    p = embed([x["text"] for x in passages])
    return _top(passages, p @ q, k)


def rank_cross(claim, passages, k=TOP_K, **_):
    scores = _cross().predict([(claim, p["text"]) for p in passages], batch_size=64,
                              show_progress_bar=False)
    return _top(passages, scores, k)


RANKERS = {
    "random": rank_random,
    "baseline": rank_baseline,
    "bm25": rank_bm25,
    "bm25_qe": rank_bm25_qe,
    "dense": rank_dense,
    "cross": rank_cross,
}
