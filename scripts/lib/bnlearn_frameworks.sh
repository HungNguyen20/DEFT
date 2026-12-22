#!/bin/bash
# Practical DEFT, HCD, CPA, CAPA and SADA with the same solver on linear Gaussian data from bnlearn networks (Table 3 of the paper),
# made by scripts/lib/gen_bnlearn_data.py: data/{network}-gauss-{samples}/{0..9}.
# Same files and settings as on the ER graphs: tests that split the variables at 0.0001, PC at 0.3, one thread per job, CPU only.
# One exception, SADA's --theta (sets of at most this size are not cut): 80 on the ER graphs and here for Link and Munin, but 10 (SADA's
# paper and the default of our earlier SADA.py) for Win95pts, whose 76 variables would never be cut at 80: SADA would be PC alone.
# Run from the DEFT folder: bash scripts/lib/bnlearn_frameworks.sh
# Options: NAMES="win95pts link munin" SOLVER=pc|varsort|icalingam|golem_1000 METHODS="deft_search hcd cpa capa sada" DATASETS="0 1 2" SAMPLES=10000
#          JOBS=10 TIMEOUT=24h THETA=10 (for all networks; use another OUT then) OUT=folder
#          deft_search: practical DEFT with the stronger order search, its default since 2026-12-21 (with SOLVER=pc its PC with prior knowledge)
#          deft, deft_pc: empirical_DEFT.py with the earlier search (2 passes of walks), for the older results; with SOLVER=pc, deft is
#          gcastle's PC from scratch (--pc gcastle) and deft_pc the PC with prior knowledge
#          METHODS may also contain pc_causallearn and pc_gcastle: PC alone. These two and deft_pc only with SOLVER=pc
#          DATA=gauss (the default: edge weights 0.5 to 2) or gauss-w0.25-1 (gen_bnlearn_data.py --weights 0.25 1): middle part of the
#          names of the data folders, data/{network}-{DATA}-{samples}; the summary of other data is summary_{DATA}_{solver}.txt
# Results: OUT/{network}-{DATA}-{samples}/{solver}/{method}/{dataset}. Finished runs are skipped when the script is started again.
set -uo pipefail
export ROOT=$PWD
if [ ! -f "$ROOT/empirical_DEFT.py" ] || [ ! -f "$ROOT/HCD/model.py" ]; then echo "run this from the DEFT folder"; exit 1; fi
export SOLVER=${SOLVER:-pc} TIMEOUT=${TIMEOUT:-24h} SAMPLES=${SAMPLES:-10000} THETA=${THETA:-} DATA=${DATA:-gauss}
case $SOLVER in pc|varsort|icalingam|golem_1000) ;; *) echo "set SOLVER to pc, varsort, icalingam or golem_1000"; exit 1;; esac
NAMES=${NAMES:-win95pts}; DATASETS=${DATASETS:-"0 1 2 3 4 5 6 7 8 9"}; JOBS=${JOBS:-10}
METHODS=${METHODS:-"deft_search hcd cpa capa sada"}
OUT=${OUT:-runs/frameworks/bnlearn}; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd); export OUT
export CASTLE_BACKEND=pytorch CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TQDM_DISABLE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

for name in $NAMES; do for i in $DATASETS; do for f in data groundtruth; do
  if [ ! -s "data/$name-$DATA-$SAMPLES/$i/$f.csv" ]; then echo "missing: data/$name-$DATA-$SAMPLES/$i/$f.csv"; exit 1; fi
done; done; done
for m in $METHODS; do
  case $m in
    deft_search|deft|hcd|cpa|capa|sada) ;;
    deft_pc|pc_causallearn|pc_gcastle) if [ "$SOLVER" != pc ]; then echo "$m needs SOLVER=pc"; exit 1; fi;;
    *) echo "unknown method $m"; exit 1;;
  esac
done

one() {  # network, dataset, method
  set_name=$1-$DATA-$SAMPLES; data=$ROOT/data/$set_name/$2; dir=$OUT/$set_name/$SOLVER/$3/$2; log=$dir/run.log; name="$3 $1 dataset $2"
  paths="--data_path $data/data.csv --groundtruth_path $data/groundtruth.csv"; csv="--solver $SOLVER $paths --output $dir/result.csv"
  theta=$THETA; if [ -z "$theta" ]; then if [ "$1" = win95pts ]; then theta=10; else theta=80; fi; fi
  case $3 in
    deft_search) run="empirical_DEFT.py --solver $SOLVER $paths --out_dir $dir";;
    deft) pc_variant=""; if [ "$SOLVER" = pc ]; then pc_variant="--pc gcastle"; fi
          run="empirical_DEFT.py --insertion_rounds 0 --solver $SOLVER $pc_variant $paths --out_dir $dir";;
    deft_pc) run="empirical_DEFT.py --solver pc --insertion_rounds 0 $paths --out_dir $dir";;
    hcd)  run="scripts/lib/hcd_authors.py --hcd_dir $ROOT/HCD --pre_gate 0.0001 $csv";;
    cpa)  run="CPA/CPA_faithful.py $csv";;
    capa) run="CAPA/CAPA_faithful.py $csv";;
    sada) run="SADA/SADA_faithful.py --theta $theta $csv";;
    pc_*) run="scripts/lib/pc_standalone.py --implementation ${3#pc_} $paths --out_dir $dir";;
  esac
  if [ -s "$dir/result.json" ] || { [ -s "$dir/result.csv" ] && [ "$(wc -l < "$dir/result.csv")" -ge 2 ]; }; then
    echo "[$(date +%H:%M:%S)] $name already done"; return 0; fi
  cmd="python $ROOT/$run"; mkdir -p "$dir"
  { echo "# Purpose: $3 with $SOLVER on $set_name, dataset $2"; echo "# Bash Command: timeout $TIMEOUT $cmd"; echo "# Log:"; } > "$log"
  # HCD's code appends setsinf.csv to the working folder, so every run works in its own
  if ! (cd "$dir" && exec timeout -k 60 "$TIMEOUT" $cmd) >> "$log" 2>&1; then
    echo "[$(date +%H:%M:%S)] $name FAILED or stopped after $TIMEOUT: $(tail -n 1 "$log" | cut -c1-160)"; return 1; fi
  if [ -s "$dir/result.json" ]; then
    line=$(sed '/scores_baseline/,$d' "$dir/result.json" | grep -E '"(runtime_seconds|F1|SHD|solver_failures)"' | tr -d '\n' | tr -s ' ')
  else line=$(tail -n 1 "$log"); fi
  echo "[$(date +%H:%M:%S)] $name: $line"
}
export -f one

echo "[$(date +%H:%M:%S)] networks: $NAMES; data: $DATA; solver: $SOLVER; output folder: $OUT, $JOBS jobs at a time"
status=0
for name in $NAMES; do for i in $DATASETS; do for m in $METHODS; do echo "$name $i $m"; done; done; done \
  | xargs -P "$JOBS" -n 3 bash -c 'one "$0" "$1" "$2"' || status=1

label=; if [ "$DATA" != gauss ]; then label=${DATA}_; fi
python - <<'P' | tee "$OUT/summary_$label$SOLVER.txt"
import glob, json, os
import pandas as pd
order = ["deft_search", "deft_pc", "deft", "hcd", "cpa", "capa", "sada", "pc_causallearn", "pc_gcastle"]
columns = ["precision", "recall", "F1", "spurious", "SHD", "runtime_s"]
rows, failures = [], 0
for folder in glob.glob(os.path.join(os.environ["OUT"], f"*-{os.environ['DATA']}-{os.environ['SAMPLES']}", os.environ["SOLVER"], "*", "[0-9]*")):
    data, _, method, dataset = folder.split(os.sep)[-4:]
    row = {"data": data, "method": method, "dataset": int(dataset)}
    if os.path.exists(os.path.join(folder, "result.json")):
        with open(os.path.join(folder, "result.json")) as f:
            r = json.load(f)
        failures += r.get("statistics", {}).get("solver_failures", 0)
        rows.append({**row, **r["scores"], "runtime_s": r["runtime_seconds"]})
    elif os.path.exists(os.path.join(folder, "result.csv")):
        table = pd.read_csv(os.path.join(folder, "result.csv"))
        if len(table):
            r = table.iloc[-1]
            rows.append({**row, **dict(zip(columns, [r["P"], r["R"], r["F1"], r["S"], r["shd"], r["time"]]))})
if not rows:
    raise SystemExit("no finished runs")
df = pd.DataFrame(rows)
df["method"] = pd.Categorical(df["method"], order, ordered=True)
groups = df.groupby(["data", "method"], observed=True)
summary = pd.DataFrame({c: groups[c].mean().map("{:.2f}".format) + " ± " + groups[c].std().map("{:.2f}".format) for c in columns})
summary.insert(0, "datasets", groups.size())
print(f"with {os.environ['SOLVER']}, mean ± standard deviation over finished datasets; crashed subproblems in practical DEFT: {failures}")
print(summary.to_string())
print("\nF1 per dataset")
print(df.pivot_table(index=["data", "dataset"], columns="method", values="F1", observed=True).round(3).to_string())
P
if [ $status = 1 ]; then echo "[$(date +%H:%M:%S)] finished, but some runs FAILED"; else echo "[$(date +%H:%M:%S)] all runs finished"; fi
exit $status
