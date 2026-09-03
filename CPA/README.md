# Paper-faithful CPA with oracle partition CIT

This directory is an isolated implementation of the algorithms in `CPA.pdf`.
The legacy `CPA/CPA.py` and `CPA/non_oracle/` paths are intentionally unchanged.

## Paper-to-code map

- Definitions 2–3: `CachedOracleCI` validates a ground-truth DAG, canonicalizes
  `(X,Y,Z)`, caches duplicate requests, and counts physical oracle calls.
- Algorithm 1 lines 1–7: `build_oracle_ci_table` searches every unordered pair
  and every global conditioning set through `k_par`; `build_superstructure`
  removes a pair as soon as any such set d-separates it.
- Definitions 4–7: `construct_adjoint_graph`, `spectral_bisection`, and
  `map_spectral_cut` implement the line/adjoint graph, Fiedler split, crossing
  adjoint edges `CA`, middle set `M`, causal cut `C=M union N(M)`, and the two
  overlapping subproblems.
- Algorithm 2: `run_bounded_pc` searches the local skeleton through `k_pc`,
  then applies unshielded-collider orientation and rules R1–R3.
- The paper merge is implemented by `merge_local_graphs`; only contradictory
  directions use a seeded 50/50 choice.

## CIT contract

`CIT` is the number of cache misses issued to `CitOracle` during decomposition
only. Each canonical `(min(X,Y), max(X,Y), sorted(unique(Z)))` miss increments
the count exactly once. PC tests on observed data and cache hits never increment
this value. A fresh oracle and counter are created for every repeat.

The rebuttal configuration uses `k_par=2`. The Python API retains a parameter so
small-order regression fixtures remain testable, while both experiment scripts
pass `--k_par 2` explicitly.

## Run from the repository root

Decomposition only:

```bash
/mnt/disk2/miniconda3/envs/hieupcvp/bin/python \
  -m CPA.rebuttal_NeurIPS.decompose_only_run \
  --data_path data/win95pts-gauss-1000/1/data.csv \
  --groundtruth_path data/win95pts-gauss-1000/1/groundtruth.csv \
  --output CPA/rebuttal_NeurIPS/res/decomposition.csv \
  --k_par 2 --repeat 1
```

Full CPA plus bounded PC:

```bash
/mnt/disk2/miniconda3/envs/hieupcvp/bin/python \
  -m CPA.rebuttal_NeurIPS.run \
  --routine PC --datatype continuous \
  --data_path data/win95pts-gauss-1000/1/data.csv \
  --groundtruth_path data/win95pts-gauss-1000/1/groundtruth.csv \
  --output CPA/rebuttal_NeurIPS/res/full.csv \
  --k_par 2 --k_pc 3 --alpha 0.05 --merge_seed 0
```

Safe batch scripts default to one Win95pts replicate. Set `DATASET_FILTER`,
`REPLICATE`, `PYTHON_BIN`, or `OUTPUT_FILE` to override a value; set
`RUN_ALL=1` to run all five networks.

```bash
bash CPA/rebuttal_NeurIPS/semi_synthetic_cpa_decompose_only_oracle.sh
bash CPA/semi_synthetic_cpa_paper_oracle.sh
```

Each summary CSV has a strict, mode-specific header. An incompatible existing
file is rejected. The sibling `<output>.decomposition.jsonl` or
`<output>.pipeline.jsonl` contains exact per-order CIT counts, sorted
superstructure edges, every component cut (`AA`, `BA`, `CA`, `M`, `C`, `A`,
`B`), subproblems, reasons for trivial fallback, timings, and (for full runs)
local-PC and merge diagnostics.

Timing fields are wall-clock seconds: oracle setup, CI table construction,
spectral partition, total decomposition, local learner, merge, and total
pipeline. `K` is the number of executable subproblems; `V_*` summarizes their
sizes; `V_sum-d` is the overlap-node occurrence count.

## Tests

```bash
/mnt/disk2/miniconda3/envs/hieupcvp/bin/python -m pip install \
  -r CPA/rebuttal_NeurIPS/requirements-test.txt
/mnt/disk2/miniconda3/envs/hieupcvp/bin/python -m pytest \
  CPA/rebuttal_NeurIPS/tests -q
```
