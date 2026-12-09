"""NLP-WRFC: Web-Retrieval Fact-Checking of PUBHEALTH health claims.

Stages (each is cached, so re-running is cheap and does not re-spend Serper credits):
  python main.py sample            # stratified health-claim sample (25 per label)
  python main.py pools             # LLM queries -> Serper -> fetch -> chunk  (uses Serper credits)
  python main.py run               # all ranking methods x pools + controls + multihop -> verifier
  python main.py evaluate          # metrics.csv, summary.md, confusion matrices
  python main.py errors            # stratified mismatch sample for manual error analysis
  python main.py stats             # pool sizes, passage lengths, label distribution
  python main.py latency           # ranking time per method (web pool)
  python main.py figure            # all figures -> figures/
  python main.py all               # everything above
Use --limit N on pools/run/all for a quick smoke test on N claims per label.
"""
import argparse

import pandas as pd
from tqdm import tqdm

from wrfc import config
from wrfc.data import load_sample, sample_health_claims


def _subset(df: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    """First `limit` claims of each label (all claims if limit is None)."""
    return df if not limit else df.groupby("label", group_keys=False).head(limit)


# One function per command. Imports are inside the functions so that a command only loads the
# libraries it needs (e.g. `sample` does not load the neural models).

def cmd_sample(args):
    """Draw (or reload) the 100-claim sample."""
    df = sample_health_claims() if args.resample or not config.SAMPLE_PATH.exists() else load_sample()
    print(df["label"].value_counts().to_string())
    print(f"-> {config.SAMPLE_PATH}")


def cmd_pools(args):
    """Build the evidence pools of every claim, including the controlled pools."""
    from wrfc.pools import build_extra, build_pool
    df = _subset(load_sample(), args.limit)
    stats = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="pools"):
        p = build_pool(row, refresh=args.refresh)
        build_extra(row, p, refresh=args.refresh)
        stats.append({"pubhealth": len(p["pubhealth"]), "web": len(p["web"]),
                      "pages": len({x["url"] for x in p["web"]})})
    print(pd.DataFrame(stats).describe().loc[["mean", "min", "max"]].round(1).to_string())


def cmd_run(args):
    """Run every condition (or the --conditions subset) through the verifier, then multihop."""
    from wrfc.experiments import (best_method, default_conditions, load_runs, run_condition,
                                  run_multihop_condition)
    df = _subset(load_sample(), args.limit)
    conds = default_conditions()
    if args.conditions:  # e.g. "no_evidence,bm25@combined,bm25@web"
        wanted = [c.strip() for c in args.conditions.split(",") if c.strip()]
        conds = [("none", None) if c == "no_evidence" else tuple(c.split("@")) for c in wanted
                 if not c.startswith("multihop")]
        args.skip_multihop = not any(c.startswith("multihop") for c in wanted)
    print(f"verifier: {config.VERIFIER_MODEL}  ->  {config.RESULTS_DIR}")
    for method, pool in tqdm(conds, desc="conditions"):
        run_condition(df, method, pool, k=args.k)
    if args.skip_multihop:
        return
    # Multihop uses the ranker given with --multihop-method, or the best one on the combined pool.
    mh = args.multihop_method or best_method(load_runs())
    print(f"multihop with ranker: {mh}")
    run_multihop_condition(df, mh, k=args.k)


def cmd_evaluate(args):
    """Score every saved run: metrics.csv, summary.md, confusion matrices."""
    from wrfc.evaluate import evaluate
    evaluate()
    print((config.RESULTS_DIR / "summary.md").read_text())


def cmd_errors(args):
    """Export a sample of wrong predictions of one condition for manual error analysis."""
    from wrfc.error_analysis import export_errors
    from wrfc.experiments import best_method, load_runs
    cond = args.condition or f"{best_method(load_runs())}@combined"
    out = export_errors(cond, n=args.n)
    print(out["suggested_category"].value_counts().to_string())
    print(f"-> {config.RESULTS_DIR}/error_analysis_*.csv / .md  (condition {cond})")


def cmd_errors_summary(args):
    """Count the hand-filled error categories."""
    from wrfc.error_analysis import summarize_manual
    out = summarize_manual()
    print(out.read_text())


def cmd_stats(args):
    """Dataset statistics: pool sizes, passage lengths, label distribution."""
    from wrfc.stats import dataset_stats
    print(dataset_stats()["md"].read_text())


def cmd_latency(args):
    """Time each ranking method on one pool (web by default)."""
    from wrfc.latency import measure
    measure(args.pool)
    print((config.RESULTS_DIR / "latency.md").read_text())


def cmd_figure(args):
    """Draw every figure into figures/ (PNG + PDF), skipping those whose inputs do not exist yet."""
    from wrfc.figures import comparison_figure, default_runs
    from wrfc.figures import error_figure, per_label_figure
    figs = config.ROOT / "figures"
    outs = [comparison_figure(default_runs(), figs / "verifier_comparison.png")]
    # Per-label figure: the three verifier versions (v1 prompt, v2 prompt, 12B model).
    versions = [("gemma3:4b v1 (label only)", config.ROOT / "results_v1_label_only", "#00b894"),
                ("gemma3:4b v2 (rationale first)", config.ROOT / "results", "#f47230"),
                ("gemma3:12b (v2 prompt)", config.ROOT / "results_gemma3_12b", "#257de0")]
    versions = [v for v in versions if (v[1] / "metrics.csv").exists()]
    if versions:
        outs.append(per_label_figure(versions, figs / "per_label_accuracy.png"))
    err_dir = config.ROOT / "results_gemma3_12b"
    if (err_dir / "error_analysis_bm25__web.csv").exists():
        outs.append(error_figure(err_dir, figs / "error_categories.png"))
    from wrfc.figures import latency_figure, stats_figure
    from wrfc.stats import dataset_stats
    outs.append(stats_figure(dataset_stats(), figs / "dataset_stats.png"))
    lat = config.RESULTS_DIR / "latency.csv"
    if lat.exists():
        runs = pd.read_csv(config.RESULTS_DIR / "predictions.csv")
        v = runs["t_verify"][runs["t_verify"] > 0.2] if "t_verify" in runs else pd.Series()
        outs.append(latency_figure(pd.read_csv(lat, index_col="method"),
                                   v.median() if len(v) else None, figs / "latency.png"))
    for out in outs:
        print(f"-> {out} (+ .pdf)")


def main():
    """Parse the command line and dispatch to the cmd_* function of the chosen command."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample"); s.add_argument("--resample", action="store_true")
    for name in ("pools", "run", "all"):
        p = sub.add_parser(name)
        p.add_argument("--limit", type=int, help="claims per label (smoke test)")
        p.add_argument("--refresh", action="store_true", help="rebuild pools even if cached")
        p.add_argument("--k", type=int, default=config.TOP_K)
        p.add_argument("--multihop-method", choices=["bm25", "bm25_qe", "dense", "cross"])
        p.add_argument("--conditions", help="comma-separated subset, e.g. "
                       "no_evidence,bm25@combined,bm25@web,multihop (default: all)")
        p.add_argument("--skip-multihop", action="store_true",
                       help="multihop may need new Serper searches with a new verifier")
        p.add_argument("--condition"); p.add_argument("--n", type=int, default=30)
    sub.add_parser("evaluate")
    sub.add_parser("figure")
    sub.add_parser("stats", help="pool sizes, passage lengths, label distribution")
    lt = sub.add_parser("latency", help="ranking time per method on one pool")
    lt.add_argument("--pool", default="web")
    sub.add_parser("errors-summary", help="summarise hand-filled manual_category columns")
    e = sub.add_parser("errors"); e.add_argument("--condition"); e.add_argument("--n", type=int, default=30)
    args = ap.parse_args()

    if args.cmd == "all":  # the whole pipeline, in order
        args.resample = False
        for f in (cmd_sample, cmd_pools, cmd_run, cmd_evaluate, cmd_errors):
            f(args)
    else:
        {"sample": cmd_sample, "pools": cmd_pools, "run": cmd_run,
         "evaluate": cmd_evaluate, "errors": cmd_errors,
         "figure": cmd_figure, "errors-summary": cmd_errors_summary,
         "stats": cmd_stats, "latency": cmd_latency}[args.cmd](args)


if __name__ == "__main__":
    main()
