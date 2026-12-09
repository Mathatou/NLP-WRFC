"""Re-render the figures for the two-column LaTeX report (no built-in titles: the captions
carry them). Usage: python report/make_figures.py . report/img"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2]); ROOT_IS_REPORT = True
sys.path.insert(0, str(ROOT))
from wrfc import figures as F  # noqa: E402

SIZES = {"comparison": (7.0, 3.1), "controlled": (7.0, 3.1), "per_label": (6.6, 2.5),
         "errors": (3.4, 2.0), "latency": (3.4, 2.0)}
current = {}
from matplotlib.axes import Axes
_atext = Axes.text
def atext(self, x, y, s, *a, **k):
    n = current.get("name")
    if n == "per_label" and str(s).endswith("%"):
        return None
    if n == "errors" and " " in str(s) and int(str(s).split()[0]) < 10:
        s = str(s).split()[0]
    return _atext(self, x, y, s, *a, **k)
Axes.text = atext
_xtl = Axes.set_xticklabels
def xtl(self, labels, *a, **k):
    if current.get("name") == "per_label":
        labels = [str(l).replace("gold: ", "") for l in labels]
        k["fontsize"] = 7.5
    return _xtl(self, labels, *a, **k)
Axes.set_xticklabels = xtl
_yl = Axes.set_ylabel
def yl(self, label, *a, **k):
    if current.get("name") == "per_label":
        return None
    return _yl(self, label, *a, **k)
Axes.set_ylabel = yl

_title = Axes.set_title
TITLES = {"PUBHEALTH + distractors³": "+ distractors³", "Gold + negatives⁴": "Gold + negatives⁴",
          "PUBHEALTH + web": "PUBHEALTH + web", "PUBHEALTH only": "PUBHEALTH only"}
def st(self, label, *a, **k):
    if current.get("name") in ("comparison", "controlled"):
        label = {"PUBHEALTH + distractors³": "PUBHEALTH + distr.³"}.get(label, label)
        k["fontsize"] = 8.5
    return _title(self, label, *a, **k)
Axes.set_title = st
_xt = Axes.set_xticks
def xt(self, ticks, *a, **k):
    if current.get("name") in ("comparison", "controlled"):
        ticks = [0.2, 0.4, 0.6, 0.8]
    return _xt(self, ticks, *a, **k)
Axes.set_xticks = xt
_xl = Axes.set_xlabel
def xl(self, label, *a, **k):
    n = current.get("name")
    if n in ("comparison", "controlled"):
        label = "accuracy"
    if n == "latency":
        label = "median ms per claim (log, CPU)" if ROOT_IS_REPORT else "median ms per claim (log scale, CPU)"
    return _xl(self, label, *a, **k)
Axes.set_xlabel = xl
_tp = Axes.tick_params
def tp(self, *a, **k):
    if current.get("name") == "per_label" and "labelsize" in k:
        k["labelsize"] = 7.5
    return _tp(self, *a, **k)
Axes.tick_params = tp
_subplots = plt.subplots
def subplots(*a, figsize=None, **k):
    return _subplots(*a, figsize=SIZES[current["name"]], **k)
plt.subplots = subplots
Figure.suptitle = lambda self, *a, **k: None
_text = Figure.text
def text(self, x, y, s, *a, **k):
    return None          # subtitles and footnotes move to the LaTeX captions
Figure.text = text
_legend = Figure.legend
def legend(self, *a, **k):
    k.update(bbox_to_anchor=(0.0, 1.0), loc="upper left", fontsize=8.5)
    if current["name"] not in ("comparison", "controlled"):
        k["ncol"] = 2
    if current["name"] == "errors":
        k["ncol"] = 4
        for h in k.get("handles", []):
            h.set_label(h.get_label().split(":")[0])
    return _legend(self, *a, **k)
Figure.legend = legend
_tl = Figure.tight_layout
TOPS = {"comparison": 0.90, "controlled": 0.90, "per_label": 0.84, "errors": 0.78, "latency": 1.0}
BOTS = {"comparison": 0.0, "controlled": 0.0, "per_label": 0.0, "errors": 0.0, "latency": 0.0}
def tight_layout(self, *a, **k):
    n = current["name"]
    return _tl(self, rect=(0, BOTS[n], 1, TOPS[n]))
Figure.tight_layout = tight_layout
_savefig = Figure.savefig
def savefig(self, fname, *a, **k):
    if str(fname).endswith(".png"):
        k["dpi"] = 300
    return _savefig(self, fname, *a, **k)
Figure.savefig = savefig

ALL_POOLS = list(F.POOLS)
current["name"] = "comparison"
F.POOLS = [p for p in ALL_POOLS if p[0] in ("combined", "web", "pubhealth")]
F.comparison_figure(F.default_runs(), OUT / "comparison.png")
current["name"] = "controlled"
F.POOLS = [p for p in ALL_POOLS if p[0] in ("pubhealth", "pubhealth_hard", "combined_gold")]
F.comparison_figure(F.default_runs(), OUT / "controlled.png")
F.POOLS = ALL_POOLS
import pandas as pd
current["name"] = "latency"
r = pd.read_csv(ROOT / "results" / "predictions.csv"); v = r.t_verify[r.t_verify > 0.2]
F.latency_figure(pd.read_csv(ROOT / "results" / "latency.csv", index_col="method"), v.median(),
                 OUT / "latency.png")

current["name"] = "per_label"
F.per_label_figure([("v1 (label only)", ROOT / "results_v1_label_only", "#00b894"),
                    ("v2 (rationale first)", ROOT / "results", "#f47230"),
                    ("12B (v2 prompt)", ROOT / "results_gemma3_12b", "#257de0")], OUT / "per_label.png")
current["name"] = "errors"
F.error_figure(ROOT / "results_gemma3_12b", OUT / "errors.png")
