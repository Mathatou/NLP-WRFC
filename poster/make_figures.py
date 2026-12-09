"""Re-render the report figures for the A3 poster (no built-in titles, poster-sized fonts).
Usage: python poster/make_figures.py . poster/img"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2])
sys.path.insert(0, str(ROOT))
from wrfc import figures as F  # noqa: E402

SIZES = {"comparison": (9.8, 3.7), "per_label": (5.15, 2.6), "errors": (4.7, 2.25), "latency": (3.7, 2.15)}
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
    if current.get("name") == "comparison":
        label = {"PUBHEALTH + distractors³": "PUBHEALTH + distr.³"}.get(label, label)
        k["fontsize"] = 10
    return _title(self, label, *a, **k)
Axes.set_title = st
_xt = Axes.set_xticks
def xt(self, ticks, *a, **k):
    if current.get("name") == "comparison":
        ticks = [0.2, 0.4, 0.6, 0.8]
    return _xt(self, ticks, *a, **k)
Axes.set_xticks = xt
_xl = Axes.set_xlabel
def xl(self, label, *a, **k):
    n = current.get("name")
    if n == "comparison":
        label = "accuracy"
    if n == "latency":
        label = "median ms per claim (log scale, CPU)"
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
    if y > 0.5:          # drop the subtitle line; keep footnotes
        return None
    k["fontsize"] = 7.5
    k["va"] = "bottom"
    if str(s).startswith("¹"):
        return _text(self, x, 0.045, "¹ search-API snippets of the top-5 pages.   ² PUBHEALTH first; new web search if judged insufficient.", *a, **k)
    return _text(self, x, 0.005, "³ own article + other articles' paragraphs, padded to web-pool size.   "
                 "⁴ one gold article paragraph + web + other-article paragraphs.", *a, **k)
Figure.text = text
_legend = Figure.legend
def legend(self, *a, **k):
    k.update(bbox_to_anchor=(0.0, 1.0), loc="upper left", fontsize=8.5)
    if current["name"] != "comparison":
        k["ncol"] = 2
    if current["name"] == "errors":
        k["ncol"] = 4
        for h in k.get("handles", []):
            h.set_label(h.get_label().split(":")[0])
    return _legend(self, *a, **k)
Figure.legend = legend
_tl = Figure.tight_layout
TOPS = {"comparison": 0.91, "per_label": 0.84, "errors": 0.80, "latency": 1.0}
BOTS = {"comparison": 0.11, "per_label": 0.0, "errors": 0.0, "latency": 0.0}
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

current["name"] = "comparison"
F.comparison_figure(F.default_runs(), OUT / "comparison.png", ceiling="pubhealth")
import pandas as pd
current["name"] = "latency"
r = pd.read_csv(ROOT / "results" / "predictions.csv"); v = r.t_verify[r.t_verify > 0.2]
F.latency_figure(pd.read_csv(ROOT / "results" / "latency.csv", index_col="method"), v.median(),
                 OUT / "latency.png")
