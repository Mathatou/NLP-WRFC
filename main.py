"""NLP-WRFC: Web-Retrieval Fact-Checking of PUBHEALTH health claims.

Stages (each is cached, so re-running is cheap and does not re-spend Serper credits):
  python main.py sample            # stratified health-claim sample (25 per label)
  python main.py pools             # LLM queries -> Serper -> fetch -> chunk  (uses Serper credits)
  python main.py run               # all ranking methods x pools + controls + multihop -> verifier
  python main.py evaluate          # metrics.csv, summary.md, confusion matrices
  python main.py errors            # stratified mismatch sample for manual error analysis
  python main.py all               # everything above
Use --limit N on pools/run/all for a quick smoke test on N claims per label.
"""
import argparse

import pandas as pd
from tqdm import tqdm

from wrfc import config
from wrfc.data import load_sample, sample_health_claims


def _subset(df: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    return df if not limit else df.groupby("label", group_keys=False).head(limit)


def cmd_sample(args):
    df = sample_health_claims() if args.resample or not config.SAMPLE_PATH.exists() else load_sample()
    print(df["label"].value_counts().to_string())
    print(f"-> {config.SAMPLE_PATH}")


def cmd_pools(args):
    from wrfc.pools import build_pool
    df = _subset(load_sample(), args.limit)
    stats = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="pools"):
        p = build_pool(row, refresh=args.refresh)
        stats.append({"pubhealth": len(p["pubhealth"]), "web": len(p["web"]),
                      "pages": len({x["url"] for x in p["web"]})})
    print(pd.DataFrame(stats).describe().loc[["mean", "min", "max"]].round(1).to_string())


def cmd_run(args):
    from wrfc.experiments import (best_method, default_conditions, load_runs, run_condition,
                                  run_multihop_condition)
    df = _subset(load_sample(), args.limit)
    for method, pool in tqdm(default_conditions(), desc="conditions"):
        run_condition(df, method, pool, k=args.k)
    mh = args.multihop_method or best_method(load_runs())
    print(f"multihop with ranker: {mh}")
    run_multihop_condition(df, mh, k=args.k)


def cmd_evaluate(args):
    from wrfc.evaluate import evaluate
    evaluate()
    print((config.RESULTS_DIR / "summary.md").read_text())


def cmd_errors(args):
    from wrfc.error_analysis import export_errors
    from wrfc.experiments import best_method, load_runs
    cond = args.condition or f"{best_method(load_runs())}@combined"
    out = export_errors(cond, n=args.n)
    print(out["suggested_category"].value_counts().to_string())
    print(f"-> {config.RESULTS_DIR}/error_analysis_*.csv / .md  (condition {cond})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample"); s.add_argument("--resample", action="store_true")
    for name in ("pools", "run", "all"):
        p = sub.add_parser(name)
        p.add_argument("--limit", type=int, help="claims per label (smoke test)")
        p.add_argument("--refresh", action="store_true", help="rebuild pools even if cached")
        p.add_argument("--k", type=int, default=config.TOP_K)
        p.add_argument("--multihop-method", choices=["bm25", "bm25_qe", "dense", "cross"])
        p.add_argument("--condition"); p.add_argument("--n", type=int, default=30)
    sub.add_parser("evaluate")
    e = sub.add_parser("errors"); e.add_argument("--condition"); e.add_argument("--n", type=int, default=30)
    args = ap.parse_args()

    if args.cmd == "all":
        args.resample = False
        for f in (cmd_sample, cmd_pools, cmd_run, cmd_evaluate, cmd_errors):
            f(args)
    else:
        {"sample": cmd_sample, "pools": cmd_pools, "run": cmd_run,
         "evaluate": cmd_evaluate, "errors": cmd_errors}[args.cmd](args)


if __name__ == "__main__":
    main()
