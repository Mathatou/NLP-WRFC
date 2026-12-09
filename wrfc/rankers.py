"""Passage ranking / selection methods. Each ranker: (claim, passages, k, **ctx) -> top-k passages.

Every method scores the candidate passages against the claim text and returns the k best, each
with a "score" field added. Extra context (claim_id, queries, snippets, pool_name) is passed to all
rankers as keyword arguments; each one takes what it needs and ignores the rest (**_).

  random   : control, k passages at random
  baseline : no ranking, the search engine's own snippets (or the first article passages)
  bm25     : lexical, word overlap with the claim
  bm25_qe  : BM25 with the claim expanded by the LLM-written search queries
  dense    : semantic, cosine similarity of sentence embeddings (bi-encoder)
  cross    : semantic, a model that reads claim and passage together (cross-encoder)
"""
import random
import re
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from .config import CROSS_MODEL, DENSE_MODEL, DENSE_QUERY_PREFIX, TOP_K

# Common English words ignored by BM25: they match almost every passage and carry no topic.
_STOP = set("""a an and are as at be been but by for from has have he her his i if in into is it
its of on or our she so that the their them they this to was we were what when which who will
with you your not no do does did can could would should than then there these those also about
more most just only very""".split())


def tokenize(text: str) -> list[str]:
    """Lower-case words and numbers, stop words removed: "The flu shot, 2019!" -> ["flu", "shot", "2019"]."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


def _top(passages, scores, k):
    """Return the k highest-scoring passages, best first (ties keep the pool order)."""
    order = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return [dict(passages[i], score=float(scores[i])) for i in order]


# --- controls / baseline -----------------------------------------------------
def rank_random(claim, passages, k=TOP_K, claim_id="0", **_):
    """Control: k passages drawn at random, with a seed fixed per claim and pool size."""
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
    """Okapi BM25 (k1 = 1.5, b = 0.75, the rank_bm25 defaults).

    A passage scores high when it contains the claim's words, especially rare ones (weighted by
    inverse document frequency within this pool), with diminishing returns for repeated words and
    a penalty for long passages. The statistics are computed on the claim's own pool.
    """
    # `or ["_"]`: a passage made only of stop words would be an empty document, which BM25Okapi
    # cannot handle; a dummy token gives it a score of zero instead.
    bm25 = BM25Okapi([tokenize(p["text"]) or ["_"] for p in passages])
    return _top(passages, bm25.get_scores(tokenize(claim)), k)


def rank_bm25_qe(claim, passages, k=TOP_K, queries=(), **_):
    """BM25 with LLM query rewriting: the claim expanded with the LLM-generated search queries.

    The queries add synonyms and related terms (e.g. "Guillain-Barre", "adverse events") that the
    claim itself may not contain.
    """
    bm25 = BM25Okapi([tokenize(p["text"]) or ["_"] for p in passages])
    q = tokenize(claim) + [t for qq in queries for t in tokenize(qq)]
    return _top(passages, bm25.get_scores(q), k)


# --- neural -------------------------------------------------------------------------
# The neural models are loaded once, on first use (lru_cache), and run on CPU. They are imported
# lazily so that commands that do not need them start fast.
@lru_cache(None)
def _dense():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(DENSE_MODEL, device="cpu")


@lru_cache(None)
def _cross():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(CROSS_MODEL, device="cpu")


def embed(texts: list[str], query: bool = False) -> np.ndarray:
    """Embed texts with bge-small-en-v1.5 into unit-length vectors (one row per text).

    query=True prepends the model's retrieval instruction, which bge expects on the query side
    only. Also used by pools.gold_chunk and evaluate.explanation_similarity.
    """
    if query:
        texts = [DENSE_QUERY_PREFIX + t for t in texts]
    return _dense().encode(texts, batch_size=64, normalize_embeddings=True,
                           show_progress_bar=False, convert_to_numpy=True)


def rank_dense(claim, passages, k=TOP_K, **_):
    """Bi-encoder: claim and passages are embedded separately; score = cosine similarity.

    Web passages are new for every claim, so their embeddings cannot be precomputed: this is why
    dense ranking takes seconds per claim (see latency.py).
    """
    q = embed([claim], query=True)[0]
    p = embed([x["text"] for x in passages])
    return _top(passages, p @ q, k)


def rank_cross(claim, passages, k=TOP_K, **_):
    """Cross-encoder: the model reads each (claim, passage) pair together and outputs a relevance
    score. More precise than a bi-encoder in principle, and run here on the whole pool."""
    scores = _cross().predict([(claim, p["text"]) for p in passages], batch_size=64,
                              show_progress_bar=False)
    return _top(passages, scores, k)


# Name used in condition names ("bm25@web") -> function.
RANKERS = {
    "random": rank_random,
    "baseline": rank_baseline,
    "bm25": rank_bm25,
    "bm25_qe": rank_bm25_qe,
    "dense": rank_dense,
    "cross": rank_cross,
}
