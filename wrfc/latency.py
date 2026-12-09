"""Latency per ranking method on one pool, plus the verifier's own latency from the run logs.

Answers "what does each ranker cost?": every method ranks the same pool of every claim, the time
is measured 3 times and the median kept. The verifier's time is read from the run files
(t_verify), so ranking cost can be compared with the cost of one LLM call.
"""
import time

import numpy as np
import pandas as pd

from .config import RESULTS_DIR, TOP_K
from .data import load_sample
from .experiments import load_runs
from .pools import load_pool, pool_passages
from .rankers import RANKERS

METHODS = ["random", "baseline", "bm25", "bm25_qe", "dense", "cross"]


def measure(pool_name: str = "web", repeats: int = 3) -> pd.DataFrame:
    """Time every method on `pool_name` for every claim; write latency.md / .csv; return the summary."""
    sample = load_sample()
    pools = [(r["claim"], load_pool(r["claim_id"])) for _, r in sample.iterrows()]
    rows = []
    for m in METHODS:
        rank = RANKERS[m]
        claim, pool = pools[0]  # warm-up: loads models and JIT paths outside the timing
        rank(claim, pool_passages(pool, pool_name), TOP_K, claim_id="w", queries=pool["queries"],
             snippets=pool["snippets"], pool_name=pool_name)
        for claim, pool in pools:
            ps = pool_passages(pool, pool_name)
            ts = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                rank(claim, ps, TOP_K, claim_id=pool["claim_id"], queries=pool["queries"],
                     snippets=pool["snippets"], pool_name=pool_name)
                ts.append(time.perf_counter() - t0)
            # Median of the repeats: robust to a one-off slowdown (e.g. garbage collection).
            rows.append({"method": m, "claim_id": pool["claim_id"], "n_passages": len(ps),
                         "ms": 1000 * float(np.median(ts))})
    df = pd.DataFrame(rows)
    tbl = df.groupby("method", sort=False).agg(
        mean_ms=("ms", "mean"), median_ms=("ms", "median"),
        p95_ms=("ms", lambda s: np.percentile(s, 95)), mean_passages=("n_passages", "mean")).round(2)

    runs = pd.DataFrame(load_runs())
    ver = runs["t_verify"].dropna() if "t_verify" in runs else pd.Series(dtype=float)
    ver = ver[ver > 0.2]  # cached calls return in milliseconds: keep real verifier calls only
    md = ["# Latency", "",
          f"Ranking time per claim on the **{pool_name}** pool (CPU, {repeats} repeats, median "
          f"kept; {len(sample)} claims, top-{TOP_K}). Models are loaded before timing.", ""]
    md += ["| method | mean ms | median ms | p95 ms | passages ranked |", "|---|---|---|---|---|"]
    md += [f"| {m} | {r.mean_ms} | {r.median_ms} | {r.p95_ms} | {r.mean_passages:.0f} |"
           for m, r in tbl.iterrows()]
    if len(ver):
        md += ["", f"Verifier (one LLM call, uncached, n = {len(ver)}): mean {ver.mean():.2f} s, "
               f"median {ver.median():.2f} s."]
        # Methods whose median ranking time exceeds 10 % of one verifier call.
        slow = [m for m, r in tbl.iterrows() if r.median_ms / 1000 > 0.1 * ver.median()]
        md += ["", "Ranking is negligible next to the verifier except for "
               + ", ".join(slow) + ", which embed or score every passage at query time."
               if slow else "Ranking is negligible next to the verifier for every method."]
    out = RESULTS_DIR / "latency.md"
    out.write_text("\n".join(md) + "\n")
    df.to_csv(RESULTS_DIR / "latency_per_claim.csv", index=False)
    tbl.to_csv(RESULTS_DIR / "latency.csv")
    return tbl
