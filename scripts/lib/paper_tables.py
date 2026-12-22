"""
The tables of docs/TMLR_2027_DEFT.pdf from finished runs: mean ± sample standard deviation over the finished datasets.
Standard library only. Run from the DEFT folder:
    python scripts/lib/paper_tables.py ITEM [--runs FOLDER | --paper]
ITEM     table2, table3, table4, table7, tables8_10 or prior_knowledge (the numbers of "Empowering prior-aware subroutines", Section 5)
--runs   the RUNS folder of the scripts in scripts/ (default runs/paper); every item reads its own subfolder, table4 reads table2 and table3
--paper  the folders of the runs behind the paper, made before scripts/ was reorganized (2026-12-22)
Rows without any finished run show 0 datasets. Best values are not marked.
"""
import argparse
import csv
import glob
import json
import os
import statistics

SIZES = [("(A) d=400", "400-800"), ("(B) d=500", "500-1000")]
SOLVERS = [("pc", "PC"), ("icalingam", "ICALiNGAM"), ("golem", "GOLEM"), ("varsort", "Varsort"), ("grandag", "GraN-DAG")]
FRAMEWORKS = ["hcd", "cpa", "capa", "sada"]
NETWORKS = ["win95pts", "andes", "link", "munin"]
NOISES = [("exp", "Table 8, exponential noise"), ("gumbel", "Table 9, Gumbel noise"), ("uniformvar1", "Table 10, uniform noise, variance 1")]
PRIOR_DATA = ["ER-gauss-1000-400-800", "win95pts-gauss-w0.25-1-10000", "andes-gauss-w0.25-1-10000", "link-gauss-10000"]
HEADER = "| {} | Method | Datasets | Precision | Recall | F1 | Spurious | SHD | Runtime (s) |\n|---|---|---|---|---|---|---|---|---|"


# ---------------------------------------------------------------- reading

def runs(folder):
    """{dataset: (precision, recall, F1, spurious, SHD, runtime)} of the finished runs in folder/{dataset}."""
    found = {}
    for path in glob.glob(os.path.join(folder, "[0-9]*")):
        dataset = os.path.basename(path)
        if os.path.exists(os.path.join(path, "result.json")):
            with open(os.path.join(path, "result.json")) as f:
                r = json.load(f)
            if "scores" in r:
                s = r["scores"]
                found[int(dataset)] = (s["precision"], s["recall"], s["F1"], s["spurious"], s["SHD"], r["runtime_seconds"])
        elif os.path.exists(os.path.join(path, "result.csv")):
            with open(os.path.join(path, "result.csv")) as f:
                rows = list(csv.DictReader(f))
            if rows:
                r = rows[-1]
                found[int(dataset)] = tuple(float(r[k]) for k in ("P", "R", "F1", "S", "shd", "total_time" if "total_time" in r else "time"))
    return found


def statistics_of(folder):
    """{dataset: statistics of result.json} of the finished DEFT runs in folder/{dataset}."""
    found = {}
    for path in glob.glob(os.path.join(folder, "[0-9]*", "result.json")):
        with open(path) as f:
            found[int(path.split(os.sep)[-2])] = json.load(f)
    return found


# ---------------------------------------------------------------- printing

def mean_sd(values, digits):
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):,.{digits}f} ± {sd:,.{digits}f}"


def cells(found):
    columns = list(zip(*found.values()))
    return [mean_sd(c, d) for c, d in zip(columns, (2, 2, 2, 2, 1, 2))]


def row(group, method, found, note=""):
    if not found:
        print(f"| {group} | {method}{note} | 0 | – | – | – | – | – | – |")
    else:
        print(f"| {group} | {method}{note} | {len(found)} | " + " | ".join(cells(found)) + " |")


def delta_row(group, deft, alone):
    """DEFT against the solver alone, positive = better: higher precision, recall, F1; lower spurious rate, SHD, runtime."""
    if not deft or not alone:
        print(f"| {group} | Δ | | – | – | – | – | – | – |")
        return
    digits = (2, 2, 2, 2, 1, 2)
    # from the means as printed, as in the paper
    means = [[round(statistics.mean(c), d) for c, d in zip(zip(*found.values()), digits)] for found in (deft, alone)]
    out = [round((a - b) if i < 3 else (b - a), d) for i, ((a, b), d) in enumerate(zip(zip(*means), digits))]
    print(f"| {group} | Δ | | " + " | ".join(f"{x:+,.{d}f}" if x else f"{0:.{d}f}" for x, d in zip(out, digits)) + " |")


# ---------------------------------------------------------------- items

def table2(root, paper):
    def deft(z, s):
        return f"runs/empirical_DEFT/fast_search/table2/{z}/{s}" if paper else f"{root}/table2/deft/{z}/{s}"

    def framework(z, s, m):
        if s != "pc":
            return f"runs/frameworks/{s}/{z}/{m}" if paper else f"{root}/table2/frameworks/{s}/{z}/{m}"
        if paper:
            return {"hcd": f"runs/frameworks/hcd_authors/gate_0.0001/{z}", "cpa": f"runs/frameworks/cpa_faithful/{z}",
                    "capa": f"runs/frameworks/capa_faithful/{z}", "sada": f"runs/frameworks/sada_faithful_gcastle/{z}"}[m]
        return f"{root}/table2/frameworks/pc/hcd/gate_0.0001/{z}" if m == "hcd" else f"{root}/table2/frameworks/pc/{m}/{z}"

    def alone(z, s):
        if paper:   # GOLEM alone is our run; the other rows of the paper are the values of the original paper (docs/DEFT.pdf)
            return f"runs/empirical_DEFT/golem_learning_rate/{z}/10000:0.001" if s == "golem" else None
        return f"{root}/table2/alone_pc/{z}/causallearn" if s == "pc" else f"{root}/table2/alone/gauss/{z}/{s}"

    print("Table 2: ER graphs, Gaussian noise\n" + HEADER.format("Setting"))
    for group, z in SIZES:
        for s, name in SOLVERS:
            folder = alone(z, s)
            row(group, name + " alone", runs(folder) if folder else {}, "" if folder else " (value of the original paper, not run)")
            row(group, "+DEFT", runs(deft(z, s)))
            for m in FRAMEWORKS:
                row(group, "+" + m.upper(), runs(framework(z, s, m)))
    print("PC alone: causal-learn's PC as in baseline.py; its scores here use the correct conversion of its graph (scripts/lib/pc_standalone.py).")
    print("GOLEM in HCD, CPA, CAPA and SADA: runs stopped after 2 hours count as no result (scripts/table2.sh).")


def table3(root, paper):
    print("Table 3: bnlearn networks, PC\n" + HEADER.format("Network"))
    for network in NETWORKS:
        data = f"{network}-gauss-w0.25-1-10000"
        for m in ["deft_search"] + FRAMEWORKS:
            if paper:
                folder = f"runs/empirical_DEFT/fast_search/bnlearn/{data}/pc/{m}" if m == "deft_search" else f"runs/frameworks/bnlearn/{data}/pc/{m}"
            else:
                folder = f"{root}/table3/{data}/pc/{m}"
            found = runs(folder)
            row(network.capitalize(), "DEFT" if m == "deft_search" else m.upper(), found)
            if network == "munin" and m == "hcd" and len(found) == 10:
                kept = [found[i][5] for i in found if i not in (6, 7)]
                print(f"| | HCD runtime without datasets 6 and 7 (footnote) | {len(kept)} | | | | | | {mean_sd(kept, 2)} |")


def table4(root, paper):
    folders = [(f"ER-{z.split('-')[0]}", f"runs/empirical_DEFT/fast_search/table2/{z}/pc" if paper else f"{root}/table2/deft/{z}/pc")
               for _, z in SIZES]
    folders += [(n.capitalize(), f"runs/empirical_DEFT/fast_search/bnlearn/{n}-gauss-w0.25-1-10000/pc/deft_search" if paper
                 else f"{root}/table3/{n}-gauss-w0.25-1-10000/pc/deft_search") for n in NETWORKS]
    print("Table 4: order-search rounds of DEFT with PC\n| Dataset | d | K | Mean r | Range of r | Datasets |\n|---|---|---|---|---|---|")
    for name, folder in folders:
        found = statistics_of(folder)
        if not found:
            print(f"| {name} | – | – | – | – | 0 |")
            continue
        s = [r["statistics"] for r in found.values()]
        rounds = [x["order_search"]["rounds"] for x in s]
        print(f"| {name} | {s[0]['d']:,} | {statistics.mean(x['groups'] for x in s):,.0f} | {statistics.mean(rounds):.1f} | "
              f"{min(rounds)}–{max(rounds)} | {len(s)} |")


def table7(root, paper):
    base = "runs/frameworks/graph_types" if paper else f"{root}/table7"
    print("Table 7: bipartite (BP) and scale-free (SF) graphs, PC\n" + HEADER.format("Graph"))
    for kind in ("BP", "SF"):
        for _, z in SIZES:
            for m in ["deft_search"] + FRAMEWORKS:
                row(f"{kind}, d={z.split('-')[0]}", "DEFT" if m == "deft_search" else m.upper(),
                    runs(f"{base}/{z}/{kind}-gauss-1000-{z}/pc/{m}"))


def tables8_10(root, paper):
    def deft(noise, z, s):
        if paper:
            return (f"runs/frameworks/nongaussian/{z}/ER-{noise}-1000-{z}/pc/deft_search" if s == "pc"
                    else f"runs/empirical_DEFT/nongaussian/{noise}/{z}/{s}")
        return f"{root}/tables8_10/deft/{noise}/{z}/{s}"

    def alone(noise, z, s):
        return f"runs/standalone/{noise}/{z}/{s}" if paper else f"{root}/tables8_10/alone/{noise}/{z}/{s}"

    order = ["varsort", "pc", "icalingam", "golem", "grandag"]
    for noise, title in NOISES:
        print(f"{title}\n" + HEADER.format("Setting"))
        for group, z in SIZES:
            for s in order:
                name = dict(SOLVERS)[s]
                solo = {} if s == "pc" else runs(alone(noise, z, s))
                row(group, name + " alone", solo, " (not run)" if s == "pc" else "")
                found = runs(deft(noise, z, s))
                row(group, "+DEFT", found)
                delta_row(group, found, solo)
        print()


def prior_knowledge(root, paper):
    """PC with and without prior knowledge inside DEFT: tests and accuracy on the datasets that both variants finished."""
    base = "runs/empirical_DEFT/v2" if paper else f"{root}/prior_knowledge"
    print("PC tests in DEFT without (textbook) and with (prior) prior knowledge, earlier order search (--insertion_rounds 0)")
    print("| Data | Datasets | Tests without | Tests with | Fewer, in total | Fewer, per dataset (min–max) | Fewer on | "
          "F1 without → with | SHD without → with |\n|---|---|---|---|---|---|---|---|---|")
    for data in PRIOR_DATA:
        textbook, prior = (statistics_of(f"{base}/{data}/{v}") for v in ("textbook", "prior"))
        both = sorted(set(textbook) & set(prior))
        if not both:
            print(f"| {data} | 0 | – | – | – | – | – | – | – |")
            continue
        t, p = ([r[i]["statistics"]["pc_tests"] for i in both] for r in (textbook, prior))
        per = [100 * (1 - b / a) for a, b in zip(t, p)]
        f1, shd = ([statistics.mean(r[i]["scores"][k] for i in both) for r in (textbook, prior)] for k in ("F1", "SHD"))
        print(f"| {data} | {len(both)} | {mean_sd(t, 0)} | {mean_sd(p, 0)} | {100 * (1 - sum(p) / sum(t)):.1f}% | "
              f"{mean_sd(per, 1)}% ({min(per):.1f} to {max(per):.1f}) | {sum(b < a for a, b in zip(t, p))} of {len(both)} | "
              f"{f1[0]:.3f} → {f1[1]:.3f} | {shd[0]:.1f} → {shd[1]:.1f} |")


ITEMS = {"table2": table2, "table3": table3, "table4": table4, "table7": table7, "tables8_10": tables8_10,
         "prior_knowledge": prior_knowledge}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("item", choices=list(ITEMS))
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--runs", default="runs/paper", help="RUNS folder of the scripts in scripts/.")
    where.add_argument("--paper", action="store_true", help="Folders of the runs behind the paper.")
    options = parser.parse_args()
    ITEMS[options.item](options.runs.rstrip("/"), options.paper)
