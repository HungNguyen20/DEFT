"""
Figure of scripts/scalability.sh: DEFT's decomposition time against the number of variables d as three stacked areas, in the order of the
algorithm: grouping (marginal tests and groups), order search, parent groups. The top of the stack is the total decomposition time.
Means over the graphs at each d; y-axis logarithmic. Reads RUNS/scalability/ER-gauss-{n}-{d}-{2d}/{graph}/result.json. Needs matplotlib.
On a logarithmic axis the thickness of a band does not show its share of the time: a band of a few seconds on top of a thousand looks thin.
Run from the DEFT folder: python scripts/lib/plot_scalability_steps.py [--runs RUNS] [--out FOLDER]
Writes scalability_steps.png and scalability_steps.csv (the plotted numbers) to FOLDER (default RUNS/scalability).
"""
import argparse
import csv
import glob
import json
import math
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e3e3e3"
STEPS = [("marginal_and_grouping", "Grouping", "#00785f"), ("refinement", "Order search", "#1f5fae"),
         ("group_discovery", "Parent groups", "#9a6a00")]                       # bottom to top; colors of Figure 4

parser = argparse.ArgumentParser()
parser.add_argument("--runs", default="runs/paper")
parser.add_argument("--out", default=None)
options = parser.parse_args()
out = options.out or os.path.join(options.runs, "scalability")

found = {}   # d: list of seconds per step
for path in glob.glob(os.path.join(options.runs, "scalability", "ER-gauss-*-*-*", "[0-9]*", "result.json")):
    with open(path) as f:
        s = json.load(f)["statistics"]
    found.setdefault(s["d"], []).append(s["seconds"])
if not found:
    raise SystemExit("no finished runs in " + os.path.join(options.runs, "scalability"))
ds = sorted(found)
means = {key: [statistics.mean(x[key] for x in found[d]) for d in ds] for key, _, _ in STEPS}

os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "scalability_steps.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["d", "graphs", *(key for key, _, _ in STEPS), "total"])
    for i, d in enumerate(ds):
        parts = [means[key][i] for key, _, _ in STEPS]
        writer.writerow([d, len(found[d]), *(round(v, 2) for v in parts), round(sum(parts), 2)])

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(4.2, 2.8))

floor = 10 ** (math.floor(math.log10(min(means[STEPS[0][0]]))) - 1)           # a log axis has no zero: the stack starts here
below = [floor] * len(ds)
handles = []
for key, label, color in STEPS:
    above = [b + v for b, v in zip(below, means[key])]
    handles.append(ax.fill_between(ds, below, above, facecolor=color, lw=0, alpha=0.9, label=label, zorder=2))
    below = above
ax.plot(ds, below, color=INK, lw=1, marker="o", ms=3, zorder=3)                # total
ax.set(xscale="log", yscale="log", xlabel="Number of variables $d$", ylabel="Decomposition time (s)", ylim=(floor, None),
       xlim=(ds[0], ds[-1]))
ax.set_xticks([d for d in ds if d in (100, 250, 500, 1000, 2000)] or ds)
ax.get_xaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}"))
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax.grid(True, which="major", color=GRID, lw=0.6, zorder=0)
ax.set_axisbelow(True)
ax.legend(handles[::-1], [label for _, label, _ in STEPS][::-1], frameon=False, fontsize=8, loc="upper left")   # same order as the stack

fig.tight_layout()
fig.savefig(os.path.join(out, "scalability_steps.png"), dpi=200, bbox_inches="tight")
print(f"{out}/scalability_steps.png: {len(ds)} sizes, {sum(map(len, found.values()))} runs")
