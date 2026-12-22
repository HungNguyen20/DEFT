#!/bin/bash
# empirical_DEFT.py --solver pc (PC with prior knowledge from earlier subproblems) against empirical_DEFT.py with gcastle's PC (before 2026-12-22 its --solver pc), on data where the latter has
# already been run: bnlearn (runs/frameworks/bnlearn/{data}/pc/deft) and Table 2 (A), (B) (runs/empirical_DEFT/table2/{size}/pc).
# Variants: prior     the new version
#           textbook  the same PC without prior knowledge
#           gcastle   the old PC with faster tests; its graphs must equal those of empirical_DEFT.py
# Run from the DEFT folder: bash scripts/lib/deft_v2.sh
# Options: SMOKE=1 (dataset 0 of Win95pts and (A); stops with an error if a gcastle graph differs from the old one)
#          DATA="andes-gauss-w0.25-1-10000" VARIANTS="prior textbook gcastle" DATASETS="0 1 2" JOBS=12 TIMEOUT=2h OUT=folder
# One thread per job, CPU only. Finished runs are skipped when the script is started again.
set -uo pipefail
if [ ! -f empirical_DEFT.py ]; then echo "run this from the DEFT folder"; exit 1; fi
export SMOKE=${SMOKE:-0} TIMEOUT=${TIMEOUT:-2h} OUT=${OUT:-runs/empirical_DEFT/v2}; JOBS=${JOBS:-12}
VARIANTS=${VARIANTS:-"prior textbook gcastle"}
if [ "$SMOKE" = 1 ]; then DATA="win95pts-gauss-w0.25-1-10000 ER-gauss-1000-400-800"; DATASETS="0"
else DATA=${DATA:-"win95pts-gauss-w0.25-1-10000 ER-gauss-1000-400-800 andes-gauss-w0.25-1-10000 link-gauss-10000"}; DATASETS=${DATASETS:-"0 1 2 3 4 5 6 7 8 9"}; fi
export DATA DATASETS PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" CASTLE_BACKEND=pytorch
mkdir -p "$OUT"

one() {  # data, dataset, variant
  out=$OUT/$1/$3/$2; log=$out/run.log; name="$3 $1 dataset $2"
  if [ -s "$out/result.json" ]; then echo "[$(date +%H:%M:%S)] $name already done"; return 0; fi
  cmd="python empirical_DEFT.py --solver pc --insertion_rounds 0 --pc $3 --data_path data/$1/$2/data.csv --groundtruth_path data/$1/$2/groundtruth.csv --out_dir $out"
  mkdir -p "$out"
  { echo "# Purpose: empirical_DEFT --solver pc with PC variant $3 on $1, dataset $2"; echo "# Bash Command: timeout $TIMEOUT $cmd"; echo "# Log:"; } > "$log"
  if ! timeout -k 60 "$TIMEOUT" $cmd >> "$log" 2>&1; then
    echo "[$(date +%H:%M:%S)] $name FAILED or stopped after $TIMEOUT: $(tail -n 1 "$log" | cut -c1-160)"; return 1; fi
  echo "[$(date +%H:%M:%S)] $name:$(grep -E '"(runtime_seconds|pc_tests|F1|SHD)"' "$out/result.json" | tr -d '\n' | tr -s ' ')"
}
export -f one

echo "[$(date +%H:%M:%S)] output folder: $OUT, $JOBS jobs at a time"
status=0
for z in $DATA; do for g in $DATASETS; do for v in $VARIANTS; do echo "$z $g $v"; done; done; done \
  | xargs -P "$JOBS" -n 3 bash -c 'one "$0" "$1" "$2"' || status=1

python - <<'P' > "$OUT/summary.tmp" || status=1
import json, os
import pandas as pd
def load(folder):
    path = os.path.join(folder, "result.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)
def old_folder(data):
    if data.startswith("ER-gauss-1000-"):
        return os.path.join("runs", "empirical_DEFT", "table2", data[len("ER-gauss-1000-"):], "pc")
    return os.path.join("runs", "frameworks", "bnlearn", data, "pc", "deft")
smoke, rows, same, compared = os.environ["SMOKE"] == "1", [], 0, 0
for data in os.environ["DATA"].split():
    for dataset in os.environ["DATASETS"].split():
        folders = {"old (empirical_DEFT)": os.path.join(old_folder(data), dataset)}
        folders.update({v: os.path.join(os.environ["OUT"], data, v, dataset) for v in ("gcastle", "textbook", "prior")})
        found = {name: load(folder) for name, folder in folders.items()}
        for name, r in found.items():
            if r:
                t = r["statistics"]
                rows.append({"data": data, "version": name, "dataset": int(dataset), **r["scores"], "runtime_s": r["runtime_seconds"],
                             "pc_s": t["seconds"]["local_and_merge"], "pc_tests": t.get("pc_tests"),
                             "complete": all(found.values())})
        if found["old (empirical_DEFT)"] and found["gcastle"]:
            compared += 1
            a, b = (pd.read_csv(os.path.join(folders[name], "graph.csv")).to_numpy() != 0 for name in ("old (empirical_DEFT)", "gcastle"))
            same += (a == b).all()
            if (a != b).any():
                print(f"{data} dataset {dataset}: gcastle variant and empirical_DEFT.py differ in {int((a != b).sum())} entries")
if not rows:
    raise SystemExit("no finished runs")
df = pd.DataFrame(rows)
df["version"] = pd.Categorical(df["version"], ["old (empirical_DEFT)", "gcastle", "textbook", "prior"], ordered=True)
def table(part):
    groups = part.groupby(["data", "version"], observed=True)
    out = pd.DataFrame({c: groups[c].mean().map("{:.2f}".format) + " ± " + groups[c].std().map("{:.2f}".format)
                        for c in ["precision", "recall", "F1", "spurious", "SHD", "runtime_s", "pc_s"]})
    out.insert(0, "datasets", groups.size())
    out["pc_tests"] = groups["pc_tests"].mean().map("{:.0f}".format)
    return out.to_string()
print(f"same graph as empirical_DEFT.py with the gcastle variant: {same} of {compared}")
print("\nmean ± standard deviation, only datasets that every version has finished")
print(table(df[df["complete"]]) if df["complete"].any() else "none yet")
print("\nall finished runs (the versions may cover different datasets)")
print(table(df))
if smoke and (same != compared or compared == 0):
    raise SystemExit("SMOKE FAILED: the gcastle variant does not reproduce empirical_DEFT.py")
P
mv "$OUT/summary.tmp" "$OUT/summary$([ "$SMOKE" = 1 ] && echo _smoke).txt"; cat "$OUT/summary$([ "$SMOKE" = 1 ] && echo _smoke).txt"
if [ $status = 1 ]; then echo "[$(date +%H:%M:%S)] finished, but something FAILED"; else echo "[$(date +%H:%M:%S)] all runs finished"; fi
exit $status
