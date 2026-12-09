"""Run every (ranking method x evidence pool) condition through the fixed verifier.

A *condition* is one selection method applied to one evidence pool, named "<method>@<pool>"
(e.g. "bm25@web"), plus "no_evidence" and the multihop variant. For each condition and each claim:
select k passages -> verify -> record the prediction. Each condition is saved as one JSONL file in
<RESULTS_DIR>/runs/, one line per claim, which evaluate.py then scores.
"""
import json
import time

from tqdm import tqdm

from .config import RESULTS_DIR, TOP_K
from .multihop import run_multihop
from .pools import load_pool, pool_passages
from .rankers import RANKERS
from .verifier import verify_detail

RUN_DIR = RESULTS_DIR / "runs"
POOLS = ["combined", "web", "pubhealth"]  # the original pools: article + web, web, article
# Controlled pools (gold paragraph among negatives): no search-API snippets there, so no baseline.
CONTROLLED_POOLS = ["pubhealth_hard", "combined_gold"]
METHODS = ["random", "baseline", "bm25", "bm25_qe", "dense", "cross"]
NEURAL_AND_LEXICAL = ["bm25", "bm25_qe", "dense", "cross"]  # the real rankers (no controls)


def default_conditions() -> list[tuple[str, str | None]]:
    """All (method, pool) pairs of the experiment, starting with ("none", None) = no evidence."""
    conds = [("none", None)]
    for pool in POOLS:
        for m in METHODS:
            if m == "baseline" and pool == "combined":
                continue  # API snippets are web-only: identical to baseline@web
            conds.append((m, pool))
    for pool in CONTROLLED_POOLS:
        conds += [(m, pool) for m in METHODS if m != "baseline"]
    return conds


def cond_name(method: str, pool: str | None) -> str:
    """("bm25", "web") -> "bm25@web"; ("none", None) -> "no_evidence"."""
    return "no_evidence" if method == "none" else f"{method}@{pool}"


def _slim(p: dict) -> dict:
    """Keep only the passage fields worth saving in the run file."""
    return {k: p.get(k) for k in ("pid", "source", "domain", "url", "date", "score", "text")}


def run_condition(df, method: str, pool_name: str | None, k: int = TOP_K) -> list[dict]:
    """Run one condition on every claim of `df` and save it. Returns one record per claim."""
    name = cond_name(method, pool_name)
    records = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=name, leave=False):
        t0 = time.perf_counter()
        if method == "none":  # no-evidence control: the verifier sees the claim only
            evidence = []
        else:
            pool = load_pool(row["claim_id"])
            passages = pool_passages(pool, pool_name)
            # Every ranker gets the same context; each uses only what it needs.
            evidence = RANKERS[method](row["claim"], passages, k, claim_id=row["claim_id"],
                                       queries=pool["queries"], snippets=pool["snippets"],
                                       pool_name=pool_name) if passages else []
        t1 = time.perf_counter()  # t1 - t0 = ranking time, t2 - t1 = verifier time
        v = verify_detail(row["claim"], evidence)
        t2 = time.perf_counter()
        records.append({"condition": name, "method": method, "pool": pool_name,
                        "claim_id": row["claim_id"], "gold": row["label"],
                        "pred": v["label"], "rationale": v["rationale"],
                        "t_rank": round(t1 - t0, 4), "t_verify": round(t2 - t1, 3),
                        "evidence": [_slim(p) for p in evidence]})
    save_run(name, records)
    return records


def run_multihop_condition(df, method: str, k: int = TOP_K) -> list[dict]:
    """Run the two-stage (multihop) variant with ranking method `method` on every claim."""
    name = f"multihop:{method}"
    records = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=name, leave=False):
        rec = run_multihop(row, load_pool(row["claim_id"]), method, k)
        rec.update(condition=name, method=method, pool="multihop", gold=row["label"],
                   evidence=[_slim(p) for p in rec["evidence"]])
        records.append(rec)
    save_run(name, records)
    return records


def save_run(name: str, records: list[dict]):
    """Write records as JSONL; "bm25@web" -> runs/bm25__web.jsonl (":" and "@" are unsafe in file names)."""
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    path = RUN_DIR / f"{name.replace(':', '__').replace('@', '__')}.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")


def load_runs() -> list[dict]:
    """All records of all saved conditions, as one flat list."""
    recs = []
    for path in sorted(RUN_DIR.glob("*.jsonl")):
        recs += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return recs


def best_method(records: list[dict], pool: str = "combined") -> str:
    """The ranker with the highest accuracy on `pool` (used to choose the multihop ranker)."""
    acc = {}
    for m in NEURAL_AND_LEXICAL:
        rs = [r for r in records if r["method"] == m and r["pool"] == pool]
        if rs:
            acc[m] = sum(r["pred"] == r["gold"] for r in rs) / len(rs)
    return max(acc, key=acc.get) if acc else "cross"
