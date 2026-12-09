"""Dataset statistics: pool sizes, passage lengths per source, label distribution.

Writes results/dataset_stats.md and three CSV files. These numbers describe the data, not the
results: how many candidate passages each pool offers, how long passages are, and how skewed the
PUBHEALTH labels are compared with our balanced sample.
"""
import numpy as np
import pandas as pd

from .config import CLEANED_DATASET_PATH, LABELS, RESULTS_DIR
from .data import HEALTH_SUBJECTS, load_sample
from .pools import load_extra, load_pool, pool_passages

POOL_NAMES = ["pubhealth", "web", "combined", "pubhealth_hard", "combined_gold"]


def _md(df: pd.DataFrame) -> list[str]:
    """A DataFrame as Markdown table lines (index as first column)."""
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join([str(i)] + [str(v) for v in r]) + " |" for i, r in df.iterrows()]
    return out + [""]


def passage_table(sample: pd.DataFrame) -> pd.DataFrame:
    """One row per passage of every claim: source and length in words."""
    rows = []
    for cid in sample["claim_id"]:
        pool, ex = load_pool(cid), load_extra(cid)
        # A web passage equal to a snippet comes from a page that could not be downloaded.
        snippet_texts = {s["text"] for s in pool["snippets"]}
        for p in pool["pubhealth"]:
            src = "pubhealth (gold)" if p["pid"] == ex["gold_pid"] else "pubhealth"
            rows.append((cid, src, len(p["text"].split())))
        for p in pool["web"]:
            src = "web snippet (page not fetched)" if p["text"] in snippet_texts else "web page"
            rows.append((cid, src, len(p["text"].split())))
        for p in ex["negatives"]:
            rows.append((cid, "negative (other article)", len(p["text"].split())))
    return pd.DataFrame(rows, columns=["claim_id", "source", "words"])


def dataset_stats() -> dict:
    """Compute all statistics, write them to RESULTS_DIR, and return them (used by the figures)."""
    # Pool sizes: number of candidate passages per claim in each pool.
    sample = load_sample()
    sizes = pd.DataFrame({w: [len(pool_passages(load_pool(c), w)) for c in sample["claim_id"]]
                          for w in POOL_NAMES}, index=sample["claim_id"])
    size_tbl = sizes.describe().T[["mean", "50%", "min", "max"]].round(1)
    size_tbl.columns = ["mean", "median", "min", "max"]
    size_tbl.index.name = "pool (passages per claim)"

    # Passage lengths per source (the gold paragraph is counted with the other article passages).
    pt = passage_table(sample)
    pt["group"] = pt["source"].replace({"pubhealth (gold)": "pubhealth"})
    len_tbl = pt.groupby("group")["words"].agg(["count", "mean", "median", "std"]).round(1)
    len_tbl["count"] = len_tbl["count"].astype(int)
    len_tbl.index.name = "passage source (words)"
    web_all = pt[pt["group"].str.startswith("web")]["words"]
    pub = pt[pt["group"] == "pubhealth"]["words"]

    # Label counts: whole training split, health subset, and our sample.
    full = pd.read_csv(CLEANED_DATASET_PATH, sep="\t")
    full = full[full["label"].isin(LABELS)]
    health = full[full["subjects"].fillna("").str.contains(HEALTH_SUBJECTS)]
    lab_tbl = pd.DataFrame({"PUBHEALTH train": full["label"].value_counts(),
                            "health subset": health["label"].value_counts(),
                            "our sample": sample["label"].value_counts()}).reindex(LABELS)
    lab_tbl.index.name = "label"

    md = ["# Dataset statistics", "",
          f"{len(sample)} claims. Web pages fetched per claim: 10; chunks are {150}-word windows "
          "(stride 120); a page that could not be fetched contributes its search snippet.", "",
          "## Pool sizes", ""] + _md(size_tbl) + [
          "## Passage length by source", "",
          f"PUBHEALTH passages average {pub.mean():.0f} words, web passages {web_all.mean():.0f} "
          f"(web pages alone {pt[pt.group == 'web page'].words.mean():.0f}; snippets "
          f"{pt[pt.group.str.startswith('web snippet')].words.mean():.0f}). Both are cut by the same "
          "chunker, so full chunks are 150 words; the gap comes from short last chunks and "
          "snippets.", ""] + _md(len_tbl) + [
          "## Label distribution", ""] + _md(lab_tbl)
    out = RESULTS_DIR / "dataset_stats.md"
    out.write_text("\n".join(md))
    size_tbl.to_csv(RESULTS_DIR / "dataset_stats_pools.csv")
    len_tbl.to_csv(RESULTS_DIR / "dataset_stats_lengths.csv")
    lab_tbl.to_csv(RESULTS_DIR / "dataset_stats_labels.csv")
    return {"sizes": sizes, "passages": pt, "labels": lab_tbl, "md": out}
