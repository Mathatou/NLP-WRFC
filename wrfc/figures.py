"""Comparison figure: verifiability rate per (pool x method) for several verifiers."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .config import ROOT  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# validated categorical slots 1-2 (blue, orange); marker shape is the secondary encoding
STYLES = [dict(color="#257de0", marker="o"), dict(color="#f47230", marker="s"),
          dict(color="#00b894", marker="D")]

POOLS = [("combined", "PUBHEALTH + web"), ("web", "Web only"), ("pubhealth", "PUBHEALTH only")]
ROWS = [("baseline", "API snippets / lead¹"), ("random", "random (control)"), ("bm25", "BM25"),
        ("bm25_qe", "BM25 + query exp."), ("dense", "dense bi-encoder"),
        ("cross", "cross-encoder"), ("multihop", "multihop (BM25)²")]


def _cond(method: str, pool: str) -> str:
    return "multihop:bm25" if method == "multihop" else f"{method}@{pool}"


def comparison_figure(runs: list[tuple[str, Path]], out: Path) -> Path:
    data = [(label, pd.read_csv(d / "metrics.csv").set_index("condition")) for label, d in runs]
    n_rows, offs = len(ROWS), [(i - (len(data) - 1) / 2) * 0.22 for i in range(len(data))]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
    for ax, (pool, title) in zip(axes, POOLS):
        ax.axvspan(0, 1, ymin=0, ymax=0, alpha=0)  # keep limits stable
        ax.axhspan(1 - 0.45, 1 + 0.45, color="#f4f4f4", zorder=0)  # random-control row
        for (label, m), style, off in zip(data, STYLES, offs):
            ne = m.loc["no_evidence", "accuracy"]
            ax.axvline(ne, color=style["color"], lw=1, ls=(0, (4, 3)), zorder=1)
            for r, (method, _) in enumerate(ROWS):
                cond = _cond(method, pool)
                y = r + off
                if cond not in m.index or (method == "multihop" and pool != "combined"):
                    continue
                row = m.loc[cond]
                ax.plot([row.ci95_low, row.ci95_high], [y, y], color=style["color"], lw=2,
                        solid_capstyle="round", zorder=2)
                ax.plot(row.accuracy, y, linestyle="none", markersize=8, zorder=3,
                        markeredgecolor="white", markeredgewidth=1.5, **style)
        for r, (method, _) in enumerate(ROWS):
            if not any(_cond(method, pool) in m.index and (method != "multihop" or pool == "combined")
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
    fig.legend(handles=handles, loc="upper left", ncol=len(handles), frameon=False, fontsize=9,
               bbox_to_anchor=(0.003, 0.895), labelcolor=TEXT, handletextpad=0.4,
               columnspacing=1.8)
    fig.suptitle("Verifiability rate by evidence pool and ranking method", x=0.01, y=0.985,
                 ha="left", color=TEXT, fontsize=13, fontweight="bold")
    fig.text(0.01, 0.915,"100 PUBHEALTH health claims (25 per label) · dot = accuracy, "
             "line = 95% bootstrap CI · top-5 passages", ha="left", color=TEXT2, fontsize=9)
    fig.text(0.01, 0.01, "¹ search-API snippets of the top-5 pages (web); first paragraphs of the "
             "fact-check article (PUBHEALTH).   ² stage 1: PUBHEALTH passages; stage 2 (if the "
             "verifier finds them insufficient): new web search, re-ranked together.",
             ha="left", color=TEXT2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.91))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    return out


def default_runs() -> list[tuple[str, Path]]:
    cands = [("gemma3:12b verifier", ROOT / "results_gemma3_12b"),
             ("gemma3:4b verifier", ROOT / "results")]
    return [(lbl, d) for lbl, d in cands if (d / "metrics.csv").exists()]


def _style_axis(ax):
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
