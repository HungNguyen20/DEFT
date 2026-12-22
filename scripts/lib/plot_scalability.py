"""
Figure of scripts/scalability.sh: (a) decomposition time against the number of variables d, mean and standard deviation over the graphs,
linear x, log y, with a d^3 reference line and the share of each step of DEFT inside its area at d = 1000, 1500 and 2000; (b) box plots of the subproblem sizes at each d, all subproblems of all graphs together (subproblems of
size 1 included), with a dashed line in DEFT's color at DEFT's largest subproblem over all runs. DEFT from RUNS/scalability, HCD (when it has finished runs) from RUNS/scalability_hcd, both
ER-gauss-{n}-{d}-{2d}/{graph}/result.json. Needs matplotlib.
Run from the DEFT folder: python scripts/lib/plot_scalability.py [--runs RUNS] [--out FOLDER]
Writes scalability.pdf, scalability.png, scalability.svg and scalability.csv (the plotted numbers) to FOLDER (default RUNS/scalability).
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
METHODS = {"DEFT": ("scalability", "#1f5fae", "#dbe6f4"), "HCD": ("scalability_hcd", "#c8501a", "#f6dccd")}   # colors of Figure 4
STEPS = [("marginal_and_grouping", "Grouping", "#00785f"), ("group_discovery", "Parent groups", "#9a6a00"),
         ("refinement", "Order search", "#1f5fae")]                       # DEFT's steps, bottom to top: smallest to largest; colors of plot_scalability_steps.py

parser = argparse.ArgumentParser()
parser.add_argument("--runs", default="runs/paper")
parser.add_argument("--out", default=None)
options = parser.parse_args()
out = options.out or os.path.join(options.runs, "scalability")

found = {}   # method: {d: list of (runtime, sizes, groups, seconds per step or None)}
for method, (folder, _, _) in METHODS.items():
    for path in glob.glob(os.path.join(options.runs, folder, "ER-gauss-*-*-*", "[0-9]*", "result.json")):
        with open(path) as f:
            r = json.load(f)
        s = r["statistics"]
        found.setdefault(method, {}).setdefault(s["d"], []).append((r["runtime_seconds"], s["subproblem_sizes"], s["groups"], s.get("seconds")))
if "DEFT" not in found:
    raise SystemExit("no finished runs in " + os.path.join(options.runs, "scalability"))
methods = [m for m in METHODS if m in found]
ds = sorted({d for m in methods for d in found[m]})


def quartiles(values):
    q = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else [values[0]] * 3
    return q[0], q[1], q[2]


def mean_sd(values):
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "scalability.csv"), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["method", "d", "graphs", "seconds_mean", "seconds_sd", "groups_mean", "size_mean", "size_min", "size_q1", "size_median",
                     "size_q3", "size_max"])
    for m in methods:
        for d in sorted(found[m]):
            seconds = mean_sd([x[0] for x in found[m][d]])
            sizes = [v for x in found[m][d] for v in x[1]]
            writer.writerow([m, d, len(found[m][d]), round(seconds[0], 2), round(seconds[1], 2),
                             round(statistics.mean(x[2] for x in found[m][d]), 1), round(statistics.mean(sizes), 2), min(sizes),
                             *(round(q, 2) for q in quartiles(sizes)), max(sizes)])

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 1.3]})

# (a) decomposition time; under DEFT's curve its three steps stacked, smallest at the bottom (grouping, parent groups, order search)
series = {m: (sorted(found[m]), [mean_sd([x[0] for x in found[m][d]]) for d in sorted(found[m])]) for m in methods}
xs = sorted(found["DEFT"])
steps = {key: [statistics.mean(x[3][key] for x in found["DEFT"][d]) for d in xs] for key, _, _ in STEPS}
lowest = min(min(steps[STEPS[0][0]]), *(mean - sd if mean - sd > 0 else mean for _, stats in series.values() for mean, sd in stats))
floor = min(0.1, 10 ** math.floor(math.log10(lowest)))                         # a log axis has no zero: the areas and the axis start here
below, step_handles = [floor] * len(xs), []
for key, label, color in STEPS:
    above = [b + v for b, v in zip(below, steps[key])]
    step_handles.append(left.fill_between(xs, below, above, facecolor=color, lw=0, alpha=0.4, label=label, zorder=2))   # above the grid
    below = above
bars = []
for m in methods:
    xs, stats = series[m]
    color = METHODS[m][1]
    bars.append(left.errorbar(xs, [s[0] for s in stats], yerr=[s[1] for s in stats], color=color, lw=1.5, marker="o", ms=3, capsize=3, elinewidth=1.2,
                  zorder=3, label=m))
    left.annotate(m, (xs[-1], stats[-1][0]), textcoords="offset points", xytext=(6, -3), color=color, fontsize=8)
xs = sorted(found["DEFT"])
top = statistics.mean(x[0] for x in found["DEFT"][xs[-1]])
reference = [top * (d / xs[-1]) ** 3 for d in xs]                             # through DEFT's largest d
left.plot(xs, reference, color=MUTED, lw=1, ls="--", zorder=2.5)
left.annotate("∝ $d^3$", (300, 3), ha="left", va="center", color=MUTED, fontsize=8)
left.set(yscale="log", xlabel="Number of variables $d$", ylabel="Decomposition time (s)", ylim=(floor, None))
left.set_xticks([d for d in ds if d in (100, 500, 1000, 1500, 2000)] or ds)
left.get_xaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}"))
left.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
left.grid(True, which="major", color=GRID, lw=0.6, zorder=0)
left.margins(x=0.12)
areas = left.legend(step_handles, [label for _, label, _ in STEPS], frameon=False, fontsize=8, loc="center",
                    bbox_to_anchor=(0.5, -0.3), ncol=len(STEPS), columnspacing=1.2, handlelength=1.5)   # placed after the layout, below
left.add_artist(areas)                                                          # kept when the second legend is drawn
left.legend(bars, methods, frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(methods),
            borderaxespad=0.2)                                                  # level with (a)
left.set_title("(a)", loc="left", fontsize=9, color=INK)
# inside DEFT's areas: at d = 1000, 1500 and 2000, the share of each step of DEFT's decomposition time, in the middle of its band
xs = sorted(found["DEFT"])
for i, d in enumerate(xs):
    if d not in (1000, 1500, 2000):
        continue
    total, bottom = sum(steps[key][i] for key, _, _ in STEPS), floor
    for key, _, _ in STEPS:
        top = bottom + steps[key][i]
        left.annotate(f"{100 * steps[key][i] / total:.1f}%", xy=(d, (bottom * top) ** 0.5), textcoords="offset points",
                      xytext=(0, 0), ha="center", va="center", color=MUTED, fontsize=6, zorder=4)   # middle of the band on the log axis
        bottom = top

# (b) subproblem sizes, one box per method at each d
width = 0.7 / len(methods)
for k, m in enumerate(methods):
    xs = [i for i, d in enumerate(ds) if d in found[m]]
    data = [[v for x in found[m][ds[i]] for v in x[1]] for i in xs]
    color, fill = METHODS[m][1], METHODS[m][2]
    positions = [i + (k - (len(methods) - 1) / 2) * width for i in xs]
    right.boxplot(data, positions=positions, widths=width * 0.85, patch_artist=True, whis=1.5,
                  medianprops={"color": INK, "lw": 1.5}, boxprops={"facecolor": fill, "edgecolor": color, "lw": 1},
                  whiskerprops={"color": color, "lw": 1}, capprops={"color": color, "lw": 1},
                  flierprops={"marker": "o", "ms": 2, "mfc": color, "mec": "none", "alpha": 0.4})
largest = max(v for x in found["DEFT"].values() for r in x for v in r[1])    # one line: DEFT's largest subproblem over all runs
right.axhline(largest, color=METHODS["DEFT"][1], lw=1.2, ls="--", zorder=1)
right.annotate(f"max = {largest}", (-0.55, largest), textcoords="offset points", xytext=(0, 3), ha="left", va="bottom",
               color=METHODS["DEFT"][1], fontsize=8)
right.set(yscale="log", xlabel="Number of variables $d$", ylabel="Subproblem size $|R|$")
right.set_xticks(range(len(ds)), [f"{d}" for d in ds], rotation=45 if len(ds) > 6 else 0)
right.set_xlim(-0.6, len(ds) - 0.4)
right.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
right.grid(True, axis="y", which="major", color=GRID, lw=0.6, zorder=0)
right.set_axisbelow(True)
right.legend([plt.Rectangle((0, 0), 1, 1, facecolor=METHODS[m][2], edgecolor=METHODS[m][1]) for m in methods], methods,
             frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(methods), borderaxespad=0.2)   # level with (b)
right.set_title("(b)", loc="left", fontsize=9, color=INK)

fig.tight_layout()
fig.canvas.draw()                                                               # (a)'s area legend: level with (b)'s x-axis title
title = right.xaxis.label.get_window_extent().transformed(fig.transFigure.inverted())
box = left.get_position()
areas.set_bbox_to_anchor(((box.x0 + box.x1) / 2, (title.y0 + title.y1) / 2), transform=fig.transFigure)
for extension in ("pdf", "png", "svg"):
    fig.savefig(os.path.join(out, f"scalability.{extension}"), dpi=200, bbox_inches="tight")
print(f"{out}/scalability.pdf: " + "; ".join(f"{m} {len(found[m])} sizes, {sum(map(len, found[m].values()))} runs" for m in methods))
