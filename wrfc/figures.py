"""All result figures (PNG + PDF), drawn from the metrics.csv files written by evaluate.py.

  comparison_figure  accuracy and 95 % CI per (pool x method), one panel per pool, one colour per
                     verifier; the main figure of the report and poster
  per_label_figure   accuracy per gold label with BM25, one bar per verifier version
  error_figure       hand-labelled error categories, as stacked bars
  stats_figure       pool sizes, passage lengths, label distribution
  latency_figure     median ranking time per method on a log scale
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window (works without a display)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import ROOT  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"  # main text, secondary text, grid colours
# validated categorical slots 1-2 (blue, orange); marker shape is the secondary encoding
STYLES = [dict(color="#257de0", marker="o"), dict(color="#f47230", marker="s"),
          dict(color="#00b894", marker="D")]

# (pool name in the run files, panel title), in panel order.
POOLS = [("combined", "PUBHEALTH + web"), ("web", "Web only"), ("pubhealth", "PUBHEALTH only"),
         ("pubhealth_hard", "PUBHEALTH + distractors³"), ("combined_gold", "Gold + negatives⁴")]
# (method, row label), top to bottom. The superscripts refer to the footnotes drawn under the figure.
ROWS = [("no_evidence", "no evidence (control)"), ("baseline", "API snippets / lead¹"), ("random", "random (control)"), ("bm25", "BM25"),
        ("bm25_qe", "BM25 + query exp."), ("dense", "dense bi-encoder"),
        ("cross", "cross-encoder"), ("multihop", "multihop (BM25)²")]


def _cond(method: str, pool: str) -> str:
    """Condition name of a (row, panel) cell; no_evidence and multihop do not depend on the pool."""
    if method == "no_evidence":
        return "no_evidence"
    return "multihop:bm25" if method == "multihop" else f"{method}@{pool}"


def comparison_figure(runs: list[tuple[str, Path]], out: Path, ceiling: str | None = None) -> Path:
    """Draw the main comparison figure.

    runs: (legend label, results folder) per verifier.
    ceiling: a pool whose panel is replaced by its best score (any condition), drawn per
    verifier as a dotted reference line on every other panel."""
    data = [(label, pd.read_csv(d / "metrics.csv").set_index("condition")) for label, d in runs]
    # Each verifier is drawn slightly above/below the row centre so their dots do not overlap.
    n_rows, offs = len(ROWS), [(i - (len(data) - 1) / 2) * 0.22 for i in range(len(data))]

    # Only pools that were actually run (and not the ceiling pool) get a panel.
    pools = [(p, t) for p, t in POOLS
             if any(f"bm25@{p}" in m.index for _, m in data) and p != ceiling]
    best = [m.loc[[c for c in m.index if c.endswith(f"@{ceiling}")], "accuracy"].max()
            if ceiling else None for _, m in data]
    fig, axes = plt.subplots(1, len(pools), figsize=(4.35 * len(pools), 5.2), sharey=True)
    ctrl = [i for i, (m, _) in enumerate(ROWS) if m in ("no_evidence", "random")]
    for ax, (pool, title) in zip(axes, pools):
        ax.axvspan(0, 1, ymin=0, ymax=0, alpha=0)  # keep limits stable
        for i in ctrl:
            ax.axhspan(i - 0.45, i + 0.45, color="#f4f4f4", zorder=0)  # control rows
        for (label, m), style, off in zip(data, STYLES, offs):
            ne = m.loc["no_evidence", "accuracy"]
            ax.axvline(ne, color=style["color"], lw=1, ls=(0, (4, 3)), zorder=1)
            b = best[[lbl for lbl, _ in data].index(label)]
            if b is not None and not np.isnan(b):
                ax.axvline(b, color=style["color"], lw=1.6, ls=(0, (1, 1.6)), zorder=1)
            for r, (method, _) in enumerate(ROWS):
                cond = _cond(method, pool)
                y = r + off
                # Skip cells that do not exist: multihop has one panel, no baseline on controlled pools.
                if cond not in m.index or (method == "multihop" and pool != "combined") \
                        or (method == "baseline" and pool in ("pubhealth_hard", "combined_gold")):
                    continue
                row = m.loc[cond]
                ax.plot([row.ci95_low, row.ci95_high], [y, y], color=style["color"], lw=2,
                        solid_capstyle="round", zorder=2)
                ax.plot(row.accuracy, y, linestyle="none", markersize=8, zorder=3,
                        markeredgecolor="white", markeredgewidth=1.5, **style)
        for r, (method, _) in enumerate(ROWS):
            if not any(_cond(method, pool) in m.index and (method != "multihop" or pool == "combined")
                       and not (method == "baseline" and pool in ("pubhealth_hard", "combined_gold"))
                       for _, m in data):
                ax.text(0.5, r, "n/a", color=TEXT2, fontsize=8, ha="center", va="center")
        ax.set_title(title, color=TEXT, fontsize=11, loc="left", pad=8)
        ax.set_xlim(0.15, 0.85)
        ax.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        ax.set_xticklabels([f"{t:.0%}" for t in ax.get_xticks()], color=TEXT2, fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("verifiability rate (accuracy)", color=TEXT2, fontsize=9)
    axes[0].set_yticks(range(n_rows))
    axes[0].set_yticklabels([lbl for _, lbl in ROWS], color=TEXT, fontsize=10)
    axes[0].set_ylim(n_rows - 0.5, -0.5)
    axes[1].text(0.5, -0.5, " ", fontsize=1)

    handles = [plt.Line2D([], [], linestyle="none", markersize=8, markeredgecolor="white", **st,
                          label=lbl) for (lbl, _), st in zip(data, STYLES)]
    handles.append(plt.Line2D([], [], color=TEXT2, lw=1, ls=(0, (4, 3)),
                              label="no-evidence control (verifier's colour)"))
    if ceiling:
        name = dict(POOLS)[ceiling]
        handles.append(plt.Line2D([], [], color=TEXT2, lw=1.6, ls=(0, (1, 1.6)),
                                  label=f"best {name.replace(' ', '-')} score (verifier's colour)"))
    fig.legend(handles=handles, loc="upper left", ncol=len(handles), frameon=False, fontsize=9,
               bbox_to_anchor=(0.003, 0.895), labelcolor=TEXT, handletextpad=0.4,
               columnspacing=1.8)
    fig.suptitle("Verifiability rate by evidence pool and ranking method", x=0.01, y=0.985,
                 ha="left", color=TEXT, fontsize=13, fontweight="bold")
    fig.text(0.01, 0.915,"100 PUBHEALTH health claims (25 per label) · dot = accuracy, "
             "line = 95% bootstrap CI · top-5 passages", ha="left", color=TEXT2, fontsize=9)
    fig.text(0.01, 0.035, "¹ search-API snippets of the top-5 pages (web); first paragraphs of the "
             "fact-check article (PUBHEALTH).   ² stage 1: PUBHEALTH passages; stage 2 (if the "
             "verifier finds them insufficient): new web search, re-ranked together.",
             ha="left", color=TEXT2, fontsize=8)
    if len(pools) > 3:
        fig.text(0.01, 0.01, "³ the claim's own article + chunks of random other health articles, "
                 "padded to the size of its web pool.   ⁴ one gold chunk (own-article chunk closest "
                 "to the expert explanation) + the claim's web passages + other-article chunks.",
                 ha="left", color=TEXT2, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 0.91))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    return out


def default_runs() -> list[tuple[str, Path]]:
    """The verifiers whose results exist: 12B first, then 4B."""
    cands = [("gemma3:12b verifier", ROOT / "results_gemma3_12b"),
             ("gemma3:4b verifier", ROOT / "results")]
    return [(lbl, d) for lbl, d in cands if (d / "metrics.csv").exists()]


def _style_axis(ax):
    """Minimal axis style: no frame, no tick marks, grey tick labels."""
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=TEXT2, labelsize=9)


def per_label_figure(runs: list[tuple[str, Path, str]], out: Path) -> Path:
    """Accuracy per gold label for BM25, combined vs web pool, one bar per verifier version."""
    labels = ["true", "false", "mixture", "unproven"]
    data = [(name, pd.read_csv(d / "metrics.csv").set_index("condition"), color)
            for name, d, color in runs]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    width = 0.8 / len(data)
    for ax, (pool, title) in zip(axes, [("combined", "PUBHEALTH + web"), ("web", "Web only")]):
        for i, (name, m, color) in enumerate(data):
            vals = [m.loc[f"bm25@{pool}", f"acc_{lab}"] for lab in labels]
            xs = [j + (i - (len(data) - 1) / 2) * width for j in range(len(labels))]
            ax.bar(xs, vals, width=width, color=color, edgecolor="white", linewidth=2,
                   label=name, zorder=2)
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.015, f"{v:.0%}", ha="center", va="bottom", fontsize=8,
                        color=TEXT)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([f"gold: {lab}" for lab in labels], color=TEXT, fontsize=10)
        ax.set_ylim(0, 1.08)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.set_title(title, color=TEXT, fontsize=11, loc="left", pad=8)
        _style_axis(ax)
    axes[0].set_ylabel("accuracy on claims with this gold label", color=TEXT2, fontsize=9)
    fig.suptitle("Each verifier version has a different blind spot", x=0.01, y=0.985,
                 ha="left", color=TEXT, fontsize=13, fontweight="bold")
    fig.text(0.01, 0.915, "BM25, top-5 passages · 25 claims per gold label · "
             "dashed line = chance (25%)", ha="left", color=TEXT2, fontsize=9)
    for ax in axes:
        ax.axhline(0.25, color=TEXT2, lw=1, ls=(0, (4, 3)), zorder=1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncol=len(data),
               frameon=False, fontsize=9, bbox_to_anchor=(0.003, 0.895), labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    return out


# (category in manual_category, legend label, colour), in stacking order.
ERROR_CATS = [("retrieval", "retrieval: fact not in top 5", "#257de0"),
              ("verifier", "verifier: fact present, misjudged", "#f47230"),
              ("stale", "stale: evidence from another period", "#00b894"),
              ("label", "label: gold label rates a press release", "#f2a600")]


def error_figure(results_dir: Path, out: Path) -> Path:
    """Manual error categories per condition, as 100% stacked bars with counts."""
    rows = []
    for cond, title in [("bm25__web", "Web only"), ("bm25__combined", "PUBHEALTH + web")]:
        e = pd.read_csv(results_dir / f"error_analysis_{cond}.csv")
        counts = e["manual_category"].str.strip().str.lower().value_counts()
        rows.append((f"{title}\n({len(e)} errors)", counts, len(e)))
    fig, ax = plt.subplots(figsize=(12, 3.4))
    for r, (name, counts, n) in enumerate(rows):
        left = 0.0
        for key, _, color in ERROR_CATS:
            c = int(counts.get(key, 0))
            if not c:
                continue
            w = c / n
            ax.barh(r, w, left=left, height=0.56, color=color, edgecolor="white",
                    linewidth=2, zorder=2)
            txt = f"{c} {key}" if w > 0.12 else str(c)
            ax.text(left + w / 2, r, txt, ha="center", va="center", fontsize=10,
                    color="white" if key in ("retrieval", "verifier") else TEXT,
                    fontweight="bold")
            left += w
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([n for n, _, _ in rows], color=TEXT, fontsize=10)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    _style_axis(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color, label=lab) for _, lab, color in ERROR_CATS]
    fig.legend(handles=handles, loc="upper left", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.003, 0.80), labelcolor=TEXT, handlelength=1.2)
    fig.suptitle("Web errors are mostly retrieval failures; with PUBHEALTH text, mostly the "
                 "verifier's", x=0.01, y=0.975, ha="left", color=TEXT, fontsize=13,
                 fontweight="bold")
    fig.text(0.01, 0.865, "gemma3:12b verifier, BM25 · mismatches sampled up to 7 per gold "
             "label · categories assigned by hand", ha="left", color=TEXT2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    return out


def stats_figure(stats: dict, out: Path) -> Path:
    """Pool sizes, passage length by source, label distribution."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6),
                             gridspec_kw={"width_ratios": [1.15, 1.15, 1]})
    sizes = stats["sizes"]
    names = [("pubhealth", "PUBHEALTH only"), ("web", "Web only"), ("combined", "PUBHEALTH + web"),
             ("pubhealth_hard", "PUBHEALTH + distractors"), ("combined_gold", "Gold + negatives")]
    ax = axes[0]
    for i, (k, lbl) in enumerate(names):
        v = sizes[k].to_numpy()
        ax.scatter(v, [i] * len(v), s=10, color="#257de0", alpha=0.25, zorder=2, linewidths=0)
        ax.plot([np.median(v)] * 2, [i - 0.3, i + 0.3], color=TEXT, lw=2, zorder=3)
        ax.text(v.max() * 1.12, i, f"mean {v.mean():.0f}", va="center", fontsize=8.5, color=TEXT2)
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 30, 100, 300])
    ax.set_xticklabels(["1", "3", "10", "30", "100", "300"])
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([l for _, l in names], color=TEXT, fontsize=9.5)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xlabel("passages per claim (log scale; bar = median)", color=TEXT2, fontsize=9)
    ax.set_title("Pool size", loc="left", color=TEXT, fontsize=11, pad=8)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)

    ax = axes[1]
    pt = stats["passages"]
    groups = [("pubhealth", "PUBHEALTH", "#f47230"), ("web page", "web page", "#257de0"),
              ("web snippet (page not fetched)", "web snippet", "#00b894")]
    bins = np.arange(0, 160, 10)
    for key, lbl, color in groups:
        src = pt["source"].replace({"pubhealth (gold)": "pubhealth"})
        w = pt.loc[src == key, "words"].to_numpy()
        ax.hist(w, bins=bins, histtype="step", lw=2, color=color,
                weights=np.full(len(w), 100 / max(len(w), 1)),
                label=f"{lbl}: mean {w.mean():.0f} words (n = {len(w)})")
    ax.set_xlabel("words per passage", color=TEXT2, fontsize=9)
    ax.set_ylabel("% of passages of that source", color=TEXT2, fontsize=9)
    ax.set_title("Passage length", loc="left", color=TEXT, fontsize=11, pad=8)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)

    ax = axes[2]
    lab = stats["labels"]
    share = lab / lab.sum() * 100
    cols = [("health subset", "#8c8c8c"), ("our sample", "#257de0")]
    x = np.arange(len(lab))
    for i, (c, color) in enumerate(cols):
        xs = x + (i - 0.5) * 0.38
        ax.bar(xs, share[c], width=0.38, color=color, edgecolor="white", label=f"{c} (n = "
               f"{int(lab[c].sum())})", zorder=2)
        for xx, v in zip(xs, share[c]):
            ax.text(xx, v + 1, f"{v:.0f}%", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels(lab.index, color=TEXT, fontsize=9.5)
    ax.set_ylabel("% of claims", color=TEXT2, fontsize=9)
    ax.set_title("Label distribution", loc="left", color=TEXT, fontsize=11, pad=8)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for a in axes:
        _style_axis(a)
    fig.suptitle("Dataset statistics", x=0.01, y=0.985, ha="left", color=TEXT, fontsize=13,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    return out


def latency_figure(tbl: pd.DataFrame, verifier_s: float | None, out: Path) -> Path:
    """Median ranking time per method (log scale). The snippet baseline does no ranking and
    is left out; near-zero times are drawn at a 0.01 ms floor and labelled "< 0.1 ms"."""
    labels = dict(ROWS)
    t = tbl.drop(index="baseline", errors="ignore").sort_values("median_ms")
    floor = 0.01
    fig, ax = plt.subplots(figsize=(8, 3.2))
    y = np.arange(len(t))
    ax.barh(y, t["median_ms"].clip(lower=floor), color="#257de0", height=0.6, zorder=2)
    for yy, (m, r) in zip(y, t.iterrows()):
        ms = r.median_ms
        lab = "< 0.1 ms" if ms < 0.1 else f"{ms:,.0f} ms" if ms >= 100 else f"{ms:.1f} ms"
        ax.text(max(ms, floor) * 1.25, yy, lab, va="center", fontsize=9, color=TEXT, zorder=3,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xscale("log")
    ax.set_xlim(floor / 2, 1e5)
    ax.set_ylim(-0.6, len(t) - 0.4 + (0.8 if verifier_s else 0))
    if verifier_s:
        ax.axvline(verifier_s * 1000, color="#f47230", lw=1.5, ls=(0, (4, 3)), zorder=1)
        ax.text(verifier_s * 1000 * 0.6, len(t) - 0.1, f"one verifier call ≈ {verifier_s:.1f} s",
                ha="right", va="center", fontsize=9, color="#c4501a")
    ax.set_yticks(y)
    ax.set_yticklabels([labels.get(m, m).replace("¹", "") for m in t.index], color=TEXT,
                       fontsize=9.5)
    ax.set_xlabel("median ranking time per claim (ms, log scale, CPU, ~102 passages)",
                  color=TEXT2, fontsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    _style_axis(ax)
    fig.suptitle("Ranking latency on the web pool", x=0.01, y=0.98, ha="left", color=TEXT,
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    return out
