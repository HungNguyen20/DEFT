"""
Bar plot of the subproblems that DEFT, HCD, CPA, CAPA and SADA make: their number, mean size and largest size per network.
Bars: mean over the datasets; error bars: plus/minus one standard deviation over the datasets. Log axes.
Reads finished runs only (groups.csv of DEFT, result.csv of HCD, run.log of the others). Plain Python, no packages.

Run from the DEFT folder: python scripts/lib/plot_subproblem_sizes.py [output folder] [--runs RUNS | --paper]
    --runs RUNS   the runs of scripts/table2.sh and scripts/table3.sh, RUNS/table2 and RUNS/table3 (default runs/paper)
    --paper       the runs behind Figure 4 of the paper, made before scripts/ was reorganized (2026-12-22)
Writes subproblem_sizes.svg and subproblem_sizes.csv (the plotted numbers) to the output folder (default docs/figures).
"""
import argparse
import csv
import glob
import math
import os
import re
import statistics
import sys

parser = argparse.ArgumentParser()
parser.add_argument("out", nargs="?", default="docs/figures")
where = parser.add_mutually_exclusive_group()
where.add_argument("--runs", default="runs/paper")
where.add_argument("--paper", action="store_true")
options = parser.parse_args()
OUT, RUNS = options.out, options.runs.rstrip("/")
# line color and pattern: (angle, distance between the lines)
FRAMEWORKS = {"DEFT": ("#1f5fae", [(45, 3.6)]), "HCD": ("#c8501a", [(135, 5.5)]), "CPA": ("#00785f", [(0, 5)]),
              "CAPA": ("#9a6a00", [(45, 6.5), (135, 6.5)]), "SADA": ("#b03a72", [(90, 5.5)])}
if options.paper:
    DEFT = "runs/empirical_DEFT/insertion_fast/start/{}-gauss-w0.25-1-10000"
    BNLEARN = "runs/frameworks/bnlearn/{}-gauss-w0.25-1-10000/pc/{}"
else:
    DEFT = RUNS + "/table3/{}-gauss-w0.25-1-10000/pc/deft_search"
    BNLEARN = RUNS + "/table3/{}-gauss-w0.25-1-10000/pc/{}"
NETWORKS = [("(A)", "ER, d = 400", None, "400-800"), ("(B)", "ER, d = 500", None, "500-1000"), ("Win95pts", "d = 76", "win95pts", None),
            ("Andes", "d = 223", "andes", None), ("Link", "d = 724", "link", None), ("Munin", "d = 1041", "munin", None)]
# splitting does not depend on the local solver; CPA's earlier runs with PC on (A) and (B) are of an older version, so its Varsort runs are read
if options.paper:
    ER = {"DEFT": "runs/empirical_DEFT/table2_search/{}/pc", "HCD": "runs/frameworks/hcd_authors/gate_0.0001/{}", "CPA": "runs/frameworks/varsort/{}/cpa",
          "CAPA": "runs/frameworks/capa_faithful/{}", "SADA": "runs/frameworks/sada_faithful_gcastle/{}"}
else:   # all with PC
    ER = {"DEFT": RUNS + "/table2/deft/{}/pc", "HCD": RUNS + "/table2/frameworks/pc/hcd/gate_0.0001/{}", "CPA": RUNS + "/table2/frameworks/pc/cpa/{}",
          "CAPA": RUNS + "/table2/frameworks/pc/capa/{}", "SADA": RUNS + "/table2/frameworks/pc/sada/{}"}
# title of the y-axis, where the axis starts: number of subproblems, mean size and largest size of a subproblem
R = '<tspan font-style="italic">R</tspan>'
PANELS = [('<tspan font-style="italic">K</tspan>', 0.5), (f"E[|{R}|]", 1), (f"max |{R}|", 1)]


def subproblems(framework, folder):
    """(number, mean size, largest size) of one run, None if it is not finished."""
    if framework == "DEFT":
        if not os.path.exists(folder + "/groups.csv"):
            return None
        with open(folder + "/groups.csv") as f:
            rows = list(csv.DictReader(f))
        size = {r["position"]: len(r["variables"].split()) for r in rows}
        sizes = [size[r["position"]] + sum(size[p] for p in r["parent_groups"].split()) for r in rows]
    elif framework == "HCD":
        if not os.path.exists(folder + "/result.csv"):
            return None
        with open(folder + "/result.csv") as f:
            r = list(csv.DictReader(f))[-1]
        return int(r["K"]), float(r["V_mean"]), int(r["V_max"])
    else:
        with open(folder + "/run.log", errors="replace") as f:
            found = re.search(r"(?:subproblems|subsets), sizes \[([\d, ]+)\]", f.read())
        if not found:
            return None
        sizes = [int(x) for x in found[1].split(",")]
    return len(sizes), statistics.mean(sizes), max(sizes)


table = {}
for name, _, network, size in NETWORKS:
    for framework in FRAMEWORKS:
        if network is None:
            folder = ER[framework].format(size)
        elif framework == "DEFT":
            folder = DEFT.format(network)
        else:
            folder = BNLEARN.format(network, framework.lower())
        runs = [subproblems(framework, path) for path in sorted(glob.glob(folder + "/[0-9]"))]
        runs = [r for r in runs if r is not None]
        if runs:
            table[name, framework] = len(runs), [(statistics.mean(x), statistics.stdev(x) if len(x) > 1 else 0.0) for x in zip(*runs)]

os.makedirs(OUT, exist_ok=True)
with open(OUT + "/subproblem_sizes.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["network", "framework", "datasets", "number", "number_sd", "mean_size", "mean_size_sd", "largest", "largest_sd"])
    for (name, framework), (count, values) in table.items():
        writer.writerow([name, framework, count, *(round(x, 2) for pair in values for x in pair)])

# ---------------------------------------------------------------- drawing, in the style of R's barplot(density = ..., angle = ...)
WIDTH, LEFT, RIGHT, TOP, PANEL, GAP = 1056, 70, 16, 12, 117, 22
BAR, HIGH, INK = 24, 1000, "#000000"
slot = (WIDTH - LEFT - RIGHT) / len(NETWORKS)
height = TOP + len(PANELS) * PANEL + (len(PANELS) - 1) * GAP + 84
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" '
       'font-family="DejaVu Sans, Verdana, sans-serif" font-size="14">', f'<rect width="{WIDTH}" height="{height}" fill="#ffffff"/>']


def text(x, y, content, anchor="start", extra=""):
    svg.append(f'<text x="{x:.1f}" y="{y:.1f}" fill="{INK}" text-anchor="{anchor}" {extra}>{content}</text>')


def lines(path, color=INK, width=1.0):
    svg.append(f'<path d="{path}" stroke="{color}" stroke-width="{width}" fill="none"/>')


def hatch(x, y, w, h, angle, step):
    """Path of parallel lines inside a rectangle; angle 0, 45, 90 or 135 degrees. Real lines, so they stay sharp in a PDF."""
    path = ""
    if angle == 0:
        for k in range(1, int(h / step) + 1):
            if k * step < h:
                path += f"M{x:.2f} {y + h - k * step:.2f}h{w:.2f}"
    elif angle == 90:
        for k in range(1, round(w / step)):
            path += f"M{x + k * w / round(w / step):.2f} {y:.2f}v{h:.2f}"
    else:
        gap, k = step * math.sqrt(2), 1
        while k * gap < w + h:                                    # t: distance along the left and the top side, from the lower left corner
            t = k * gap
            a, b = (max(0, t - h), min(t, h)), (min(t, w), max(0, t - w))      # both ends as (right of the left side, above the bottom)
            if angle == 135:
                a, b = (w - a[0], a[1]), (w - b[0], b[1])
            path += f"M{x + a[0]:.2f} {y + h - a[1]:.2f}L{x + b[0]:.2f} {y + h - b[1]:.2f}"
            k += 1
    return path


def bar(framework, x, y, w, h, error=""):
    color, pattern = FRAMEWORKS[framework]
    for angle, step in pattern:
        path = hatch(x, y, w, h, angle, step)
        if path:
            lines(path, color, 1.3)
    if error:
        lines(error, "#ffffff", 4)                                # keeps the error bar readable on the pattern
    svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="none" stroke="{INK}"/>')
    if error:
        lines(error, INK, 1.4)


x = LEFT + (WIDTH - LEFT - RIGHT - len(FRAMEWORKS) * 110 + 22) / 2
for framework in FRAMEWORKS:
    bar(framework, x, height - 25, 31.2, 19.2)                        # legend, below the names of the networks
    text(x + 39.6, height - 9.4, framework, extra='font-size="16.8"')
    x += 110
for p, (title, low) in enumerate(PANELS):
    top = TOP + p * (PANEL + GAP)
    base = top + PANEL

    def place(value):
        return base - PANEL * math.log(max(value, low) / low) / math.log(HIGH / low)

    axis = f"M{LEFT} {place(1000):.1f}V{base}H{WIDTH - RIGHT}"        # both axes in one line, so that they meet
    for tick in (1, 10, 100, 1000):
        axis += f"M{LEFT} {place(tick):.1f}h-7"
        text(LEFT - 11, place(tick) + 5, f"{tick}", "end")
    lines(axis)
    middle = (top + base) / 2
    text(18, middle, title, "middle", f'font-size="18" transform="rotate(-90 18 {middle:.1f})"')
    for i, (name, detail, _, _) in enumerate(NETWORKS):
        start = LEFT + slot * (i + 0.5) - len(FRAMEWORKS) * BAR / 2
        for j, framework in enumerate(FRAMEWORKS):
            x = start + j * BAR
            if (name, framework) not in table:
                text(x + BAR / 2 + 5, base - 6, f"{framework} no result", extra=f'transform="rotate(-90 {x + BAR / 2 + 5:.1f} {base - 6:.1f})"')
                continue
            mean, sd = table[name, framework][1][p]
            a, b, m = place(mean + sd), place(mean - sd), x + BAR / 2
            error = f"M{m:.1f} {a:.1f}V{b:.1f}M{m - 4:.1f} {a:.1f}h8M{m - 4:.1f} {b:.1f}h8" if sd > 0 else ""
            bar(framework, x, place(mean), BAR, base - place(mean), error)
        if p == len(PANELS) - 1:
            text(LEFT + slot * (i + 0.5), base + 24, name, "middle", 'font-size="18"')
            text(LEFT + slot * (i + 0.5), base + 46, detail, "middle", 'font-size="18"')
svg.append("</svg>")
with open(OUT + "/subproblem_sizes.svg", "w") as f:
    f.write("\n".join(svg) + "\n")
print(f"{OUT}/subproblem_sizes.svg, {len(table)} bars per panel")
