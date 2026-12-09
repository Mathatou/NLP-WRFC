"""Verifiability rate per condition, per-label breakdown, CIs, paired tests, retrieval-quality proxy.

Reads every run file written by experiments.py and writes, in RESULTS_DIR:
  metrics.csv      one row per condition with all the numbers below
  summary.md       the same as a readable table
  predictions.csv  one row per (condition, claim): gold, predicted label, rationale, timings
  confusion/       one gold x predicted confusion matrix per condition
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, f1_score

from .config import LABELS, RESULTS_DIR, SEED
from .data import load_sample
from .experiments import load_runs
from .rankers import embed


def bootstrap_ci(correct: np.ndarray, n_boot: int = 2000, seed: int = SEED) -> tuple[float, float]:
    """95 % bootstrap confidence interval of the accuracy.

    `correct` holds one boolean per claim. We redraw 100 claims with replacement 2,000 times,
    compute the accuracy of each redraw, and keep the 2.5th and 97.5th percentiles. The interval
    shows how much the accuracy could move with another sample of the same size.
    """
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct), size=(n_boot, len(correct)))
    means = correct[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar_p(a: np.ndarray, b: np.ndarray) -> float:
    """Exact McNemar test on paired correctness vectors.

    a[i], b[i]: whether conditions A and B got claim i right. Claims both got right (or both
    wrong) say nothing about which is better, so only disagreements are counted:
    n01 = claims only B got right, n10 = claims only A got right. If A and B were equally good,
    each disagreement would be a coin flip; the p-value is the probability of a split at least
    this uneven under that assumption (two-sided binomial test with p = 0.5).
    """
    n01, n10 = int(((~a) & b).sum()), int((a & ~b).sum())
    return 1.0 if n01 + n10 == 0 else float(binomtest(n01, n01 + n10, 0.5).pvalue)


def explanation_similarity(runs: pd.DataFrame) -> pd.Series:
    """Max cosine similarity between the gold journalist explanation and any top-k passage.
    A gold-free retrieval quality proxy: low values = evidence unrelated to the actual verdict reasoning."""
    sample = load_sample().set_index("claim_id")
    # Embed each distinct text once (the same passage appears in many conditions).
    expl = sample["explanation"].fillna("").astype(str)
    expl_emb = dict(zip(expl.index, embed(expl.tolist())))
    texts = sorted({p["text"] for ev in runs["evidence"] for p in ev})
    text_emb = dict(zip(texts, embed(texts))) if texts else {}
    sims = []
    for cid, ev in zip(runs["claim_id"], runs["evidence"]):
        if not ev:
            sims.append(np.nan)
            continue
        e = expl_emb[cid]
        sims.append(max(float(text_emb[p["text"]] @ e) for p in ev))
    return pd.Series(sims, index=runs.index)


# Pools that contain the claim's own article passages, hence possibly its gold paragraph.
GOLD_POOLS = {"pubhealth", "combined", "pubhealth_hard", "combined_gold", "multihop"}


def gold_in_topk(runs: pd.DataFrame) -> pd.Series:
    """1 if the claim's gold paragraph is among the top-k evidence; NaN where the pool lacks it."""
    from .pools import EXTRA_DIR
    import json
    gold = {}
    for f in EXTRA_DIR.glob("*.json"):
        gold[f.stem] = json.loads(f.read_text()).get("gold_pid")
    out = []
    for cid, pool, ev in zip(runs["claim_id"], runs["pool"], runs["evidence"]):
        g = gold.get(str(cid))
        if pool not in GOLD_POOLS or g is None:
            out.append(np.nan)
        else:
            # Match on pid *and* source: "pub-2" only identifies a passage of the claim's own article.
            out.append(float(any(p.get("pid") == g and p.get("source") == "pubhealth" for p in ev)))
    return pd.Series(out, index=runs.index)


def evaluate() -> pd.DataFrame:
    """Compute the metrics of every condition, write the output files, return metrics.csv's table."""
    runs = pd.DataFrame(load_runs())
    if runs.empty:
        raise SystemExit("No runs found: run `python main.py run` first.")
    # One row per (condition, claim). "correct" is what accuracy averages.
    runs["correct"] = runs["pred"] == runs["gold"]
    runs["expl_sim"] = explanation_similarity(runs)
    runs["gold_in_topk"] = gold_in_topk(runs)

    # paired references: no-evidence control and random evidence from the same pool
    by_cond = {c: g.set_index("claim_id")["correct"] for c, g in runs.groupby("condition")}

    rows = []
    for cond, g in runs.groupby("condition", sort=False):
        c = g["correct"].to_numpy()
        lo, hi = bootstrap_ci(c)
        # accuracy = share of claims labelled correctly (the "verifiability rate").
        # macro_f1 = mean of the per-label F1 scores: low if the verifier over-uses one label.
        row = {"condition": cond, "method": g["method"].iloc[0], "pool": g["pool"].iloc[0],
               "n": len(g), "accuracy": c.mean(), "ci95_low": lo, "ci95_high": hi,
               "macro_f1": f1_score(g["gold"], g["pred"], labels=LABELS, average="macro",
                                    zero_division=0),
               "invalid": int((g["pred"] == "invalid").sum()),
               "expl_sim": g["expl_sim"].mean(),
               "gold_recall": g["gold_in_topk"].mean()}
        # acc_<label>: accuracy on the claims whose gold label is <label> (25 claims each).
        for lab in LABELS:
            m = g["gold"] == lab
            row[f"acc_{lab}"] = g.loc[m, "correct"].mean() if m.any() else np.nan
        # pred_share_<label>: how often the verifier answered <label>, whatever the gold label.
        for lab in LABELS:
            row[f"pred_share_{lab}"] = (g["pred"] == lab).mean()
        # Paired tests against the two controls, on the claims both conditions share.
        cur = g.set_index("claim_id")["correct"]
        for ref_name, ref in [("no_evidence", "no_evidence"),
                              ("random", f"random@{row['pool']}")]:
            if ref in by_cond and ref != cond:
                common = cur.index.intersection(by_cond[ref].index)
                row[f"p_vs_{ref_name}"] = mcnemar_p(by_cond[ref][common].to_numpy(),
                                                     cur[common].to_numpy())
        if "sufficient_hop1" in g:  # multihop only: share of claims that needed the web hop
            row["hop2_rate"] = 1 - g["sufficient_hop1"].astype(float).mean()
        rows.append(row)
    metrics = pd.DataFrame(rows).sort_values(["pool", "accuracy"], ascending=[True, False],
                                             na_position="first")

    RESULTS_DIR.mkdir(exist_ok=True)
    metrics.to_csv(RESULTS_DIR / "metrics.csv", index=False)
    runs.drop(columns=["evidence"]).to_csv(RESULTS_DIR / "predictions.csv", index=False)
    cm_dir = RESULTS_DIR / "confusion"
    cm_dir.mkdir(exist_ok=True)
    for cond, g in runs.groupby("condition"):
        cm = confusion_matrix(g["gold"], g["pred"], labels=LABELS + ["invalid"])
        pd.DataFrame(cm, index=[f"gold_{l}" for l in LABELS + ["invalid"]],
                     columns=[f"pred_{l}" for l in LABELS + ["invalid"]]) \
          .to_csv(cm_dir / f"{cond.replace(':', '__').replace('@', '__')}.csv")
    write_summary(metrics)
    return metrics


def write_summary(metrics: pd.DataFrame):
    """Write summary.md: the main columns of metrics.csv as a Markdown table."""
    cols = ["condition", "n", "accuracy", "ci95_low", "ci95_high", "macro_f1",
            *[f"acc_{l}" for l in LABELS], "expl_sim", "gold_recall", "p_vs_no_evidence", "p_vs_random"]
    if "hop2_rate" in metrics:
        cols.append("hop2_rate")
    cols = [c for c in cols if c in metrics]
    t = metrics[cols].copy()
    lines = ["# Verifiability rate per condition", "",
             "accuracy = verifiability rate (% predictions matching the gold label); "
             "acc_<label> = per-label recall; expl_sim = max cosine(gold explanation, top-k "
             "evidence) as a retrieval-quality proxy; gold_recall = share of claims whose gold paragraph "
             "(own-article chunk closest to the explanation) is in the top-k, for pools that "
             "contain it; p_vs_* = exact McNemar p-values.", ""]
    header = "| " + " | ".join(cols) + " |"
    lines += [header, "|" + "---|" * len(cols)]
    for _, r in t.iterrows():
        cells = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    (RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n")
