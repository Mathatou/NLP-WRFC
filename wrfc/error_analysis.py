"""Export a stratified sample of mismatches with heuristic category suggestions for manual review.

Categories: retrieval failure / verifier failure / stale-outdated evidence.
Each mismatch gets a *suggested* category from an LLM triage (claim + date + gold explanation +
dated evidence), plus two objective signals to help the manual pass:
  - expl_sim                   : max cosine(gold explanation, top-k evidence); low = retrieval miss
  - evidence_years_after_claim : median offset of dated web evidence vs. the claim's date
The final decision goes in `manual_category`.

Workflow: `python main.py errors --condition bm25@web` writes error_analysis_<condition>.csv/.md;
a human fills the manual_category column of the CSV; `python main.py errors-summary` counts the
categories and compares them with the LLM's suggestions.
"""
import json

import numpy as np
import pandas as pd

from .config import RESULTS_DIR, SEED
from .data import load_sample
from .evaluate import explanation_similarity
from .experiments import load_runs
from .llm import chat_json
from .verifier import format_evidence

CATEGORIES = ["retrieval", "verifier", "stale"]
# The LLM's suggestion: one category and a one-sentence reason.
TRIAGE_SCHEMA = {
    "type": "object",
    "properties": {"category": {"type": "string", "enum": CATEGORIES}, "reason": {"type": "string"}},
    "required": ["category", "reason"],
}


def triage(claim, claim_date, gold, pred, explanation, evidence) -> dict:
    """Ask the LLM to suggest the main cause of one wrong prediction. Only a suggestion: the LLM
    sees the gold explanation and the evidence, but the final category is decided by hand."""
    prompt = (
        f"A fact-checking system judged the claim below as \"{pred}\" but the correct label is "
        f"\"{gold}\".\n\nClaim (published {claim_date}): \"{claim}\"\n"
        f"Expert explanation of the correct label: {explanation}\n\n"
        f"Evidence the system used:\n{format_evidence(evidence)}\n\n"
        "Classify the main cause of the error:\n"
        "- retrieval: the evidence does not contain the information needed to reach the correct label.\n"
        "- verifier: the evidence does contain what is needed, but it was misjudged.\n"
        "- stale: the evidence is about a different time period than the claim (e.g. newer findings "
        "or events that change the answer, or outdated information).\n"
        'Answer only with JSON: {"category": "...", "reason": "<one sentence>"}'
    )
    return chat_json(prompt, TRIAGE_SCHEMA, namespace="triage")


def _years_gap(claim_date, evidence) -> float | None:
    """Median number of years between the claim's date and the dates of the web evidence.

    Positive = the evidence is newer than the claim. A large gap hints at stale evidence.
    PUBHEALTH passages and undated passages are ignored; None if nothing is dated.
    """
    cd = pd.to_datetime(claim_date, errors="coerce")
    if pd.isna(cd):
        return None
    gaps = []
    for p in evidence:
        if p.get("source") == "pubhealth" or not p.get("date"):
            continue
        d = pd.to_datetime(p["date"], errors="coerce", utc=True)
        if not pd.isna(d):
            gaps.append((d.tz_localize(None) - cd).days / 365.25)
    return float(np.median(gaps)) if gaps else None


def export_errors(condition: str, n: int = 30) -> pd.DataFrame:
    """Sample up to `n` wrong predictions of `condition` (about the same number per gold label),
    add the LLM suggestion and the objective signals, and write them as CSV and Markdown."""
    runs = pd.DataFrame(load_runs())
    g = runs[runs["condition"] == condition].copy()
    if g.empty:
        raise SystemExit(f"Unknown condition {condition!r}. Available: {sorted(runs.condition.unique())}")
    g["expl_sim"] = explanation_similarity(g.reset_index(drop=True)).to_numpy()
    low = g["expl_sim"].quantile(1 / 3)  # bottom third of expl_sim in this condition = "low"
    noev = runs[runs["condition"] == "no_evidence"].set_index("claim_id")["pred"]
    sample = load_sample().set_index("claim_id")

    # Stratify by gold label so that every label's errors are represented.
    wrong = g[g["pred"] != g["gold"]]
    per_label = max(1, n // max(1, wrong["gold"].nunique()))
    picked = pd.concat([d.sample(min(len(d), per_label), random_state=SEED)
                        for _, d in wrong.groupby("gold")]) if len(wrong) else wrong

    rows = []
    for _, r in picked.iterrows():
        s = sample.loc[r["claim_id"]]
        gap = _years_gap(s["date_published"], r["evidence"])
        tri = triage(s["claim"], s["date_published"], r["gold"], r["pred"], s["explanation"],
                     r["evidence"])
        rows.append({
            "claim_id": r["claim_id"], "claim": s["claim"], "claim_date": s["date_published"],
            "gold": r["gold"], "pred": r["pred"], "pred_no_evidence": noev.get(r["claim_id"]),
            "verifier_rationale": r.get("rationale"),
            "expl_sim": round(r["expl_sim"], 3), "evidence_years_after_claim": None if gap is None else round(gap, 1),
            "low_expl_sim": bool(r["expl_sim"] < low),
            "suggested_category": tri.get("category"), "suggested_reason": tri.get("reason"),
            "manual_category": "",  # to be filled by hand
            "gold_explanation": s["explanation"],
            "evidence": json.dumps([{k: p.get(k) for k in ("source", "domain", "date", "text")}
                                    for p in r["evidence"]], ensure_ascii=False),
        })
    out = pd.DataFrame(rows)
    stem = condition.replace(":", "__").replace("@", "__")
    out.to_csv(RESULTS_DIR / f"error_analysis_{stem}.csv", index=False)

    md = [f"# Error analysis: {condition}", "",
          f"{len(out)} mismatches sampled (stratified by gold label). "
          "`suggested` is a heuristic; confirm each one and fill `manual_category` in the CSV.", ""]
    for _, r in out.iterrows():
        md += [f"## {r.claim_id}: {r.claim}",
               f"- gold **{r.gold}**, predicted **{r.pred}** (no-evidence: {r.pred_no_evidence})",
               f"- claim date {r.claim_date}; evidence median offset {r.evidence_years_after_claim} y; "
               f"expl_sim {r.expl_sim}; suggested: **{r.suggested_category}** ({r.suggested_reason})",
               f"- verifier rationale: {r.verifier_rationale}",
               f"- gold explanation: {r.gold_explanation}", "", "Evidence:"]
        for i, p in enumerate(json.loads(r.evidence), 1):
            md.append(f"{i}. ({p['source']} / {p['domain']} / {p['date']}) {p['text'][:500]}")
        md.append("")
    (RESULTS_DIR / f"error_analysis_{stem}.md").write_text("\n".join(md))
    return out


def _md_table(df: pd.DataFrame) -> list[str]:
    """A DataFrame as Markdown table lines (index as first column)."""
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row.tolist()]) + " |")
    return lines + [""]


def summarize_manual(results_dir=None) -> str:
    """Summarise the hand-filled `manual_category` columns of every error_analysis_*.csv."""
    rdir = results_dir or RESULTS_DIR
    frames = []
    for f in sorted(rdir.glob("error_analysis_*.csv")):
        e = pd.read_csv(f, dtype={"claim_id": str})
        e["condition"] = f.stem.removeprefix("error_analysis_").replace("__", "@", 1)
        frames.append(e)
    if not frames:
        raise SystemExit(f"No error_analysis_*.csv in {rdir}")
    e = pd.concat(frames, ignore_index=True)
    e["manual"] = e["manual_category"].fillna("").astype(str).str.strip().str.lower()
    missing = (e["manual"] == "").sum()
    e = e[e["manual"] != ""]
    # True when the no-evidence run was right: the retrieved evidence made the verifier worse.
    e["noev_correct"] = e["pred_no_evidence"] == e["gold"]

    md = [f"# Manual error analysis ({rdir.name})", "",
          f"{len(e)} mismatches labelled by hand" + (f", {missing} left blank" if missing else "")
          + ". Categories: retrieval (needed fact absent from top-k), verifier (fact present, "
          "misjudged), stale (evidence from a period that changes the answer)"
          + (", label (gold label questionable)" if "label" in set(e["manual"]) else "") + ".", ""]

    counts = pd.crosstab(e["condition"], e["manual"])
    pct = (counts.div(counts.sum(axis=1), axis=0) * 100).round(0).astype(int)
    md += ["## Categories per condition", ""]
    md += _md_table(counts.astype(str) + " (" + pct.astype(str) + "%)")

    for cond, g in e.groupby("condition"):
        md += [f"## {cond}: category by gold label", ""]
        md += _md_table(pd.crosstab(g["gold"], g["manual"], margins=True, margins_name="total"))

    sig = e.groupby(["condition", "manual"]).agg(
        n=("claim_id", "size"), mean_expl_sim=("expl_sim", "mean"),
        share_low_expl_sim=("low_expl_sim", "mean"),
        share_correct_without_evidence=("noev_correct", "mean"),
        median_evidence_years_after_claim=("evidence_years_after_claim", "median")).round(2)
    sig.index = [f"{c} / {m}" for c, m in sig.index]
    sig.index.name = "condition / category"
    md += ["## Objective signals per category", "",
           "share_correct_without_evidence = the no-evidence run got this claim right, i.e. "
           "the retrieved evidence made the verifier worse.", ""]
    md += _md_table(sig)

    # How often the LLM's suggested category matches the human one.
    agree = e.groupby("condition").apply(
        lambda g: (g["manual"] == g["suggested_category"]).mean(), include_groups=False).round(2)
    sugg = e.groupby("condition")["suggested_category"].agg(lambda s: s.value_counts().to_dict())
    md += ["## Agreement with the LLM triage suggestion", ""]
    md += _md_table(pd.DataFrame({"agreement": agree, "LLM suggestions": sugg}))

    out = rdir / "error_analysis_summary.md"
    out.write_text("\n".join(md))
    return out
