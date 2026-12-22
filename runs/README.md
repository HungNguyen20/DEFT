# runs/

Results of practical DEFT and of every experiment of the paper. The theoretical DEFT and the original baselines write to `res/` instead.

## Results of the scripts in scripts/

The scripts in `scripts/` write to `runs/paper/` (another folder with `RUNS=folder`). Every run has its own folder, named by the dataset number, with:

- `run.log`: the command (first lines) and its output;
- `result.json` (DEFT, solvers alone) or `result.csv` (HCD, CPA, CAPA, SADA): scores and runtime;
- `graph.csv`: the learned graph (DEFT and solvers alone); DEFT also writes `groups.csv`, its groups and parent groups.

| Paper | Folder |
|---|---|
| Table 2 | `paper/table2/deft/{size}/{solver}/{graph}`: DEFT |
| | `paper/table2/frameworks/pc/hcd/gate_0.0001/{size}/{graph}`, `paper/table2/frameworks/pc/{cpa,capa,sada}/{size}/{graph}`: frameworks with PC |
| | `paper/table2/frameworks/{solver}/{size}/{hcd,cpa,capa,sada}/{graph}`: frameworks with the other subroutines |
| | `paper/table2/alone/gauss/{size}/{solver}/{graph}`, `paper/table2/alone_pc/{size}/causallearn/{graph}`: subroutines alone |
| Table 3 | `paper/table3/{network}-gauss-w0.25-1-10000/pc/{deft_search,hcd,cpa,capa,sada}/{dataset}` (`deft_search` is DEFT) |
| Table 4 | `paper/table4.md` |
| Figure 4 | `paper/figure4/subproblem_sizes.svg` and `.csv` |
| Section 5 | `paper/prior_knowledge/{data}/{prior,textbook}/{dataset}` |
| Table 7 | `paper/table7/{size}/{BP,SF}-gauss-1000-{size}/pc/{method}/{graph}` |
| Tables 8 to 10 | `paper/tables8_10/deft/{noise}/{size}/{solver}/{graph}`, `paper/tables8_10/alone/{noise}/{size}/{solver}/{graph}` |
| Components of DEFT (not in the paper yet) | `paper/ablation_components/{data}/{full,walks,no_search,singleton}/{dataset}` (DEFT with PC: `graph.csv`, `groups.csv`, `result.json`); table in `paper/ablation_components/` |
| Scalability in d (not in the paper yet) | `paper/scalability/ER-gauss-5000-{d}-{2d}/{graph}` (DEFT's decomposition: `groups.csv`, `result.json`) and `paper/scalability_hcd/ER-gauss-5000-{d}-{2d}/{graph}` (HCD's: `clusters.csv`, `result.json`); figure and table in `paper/scalability/` |

`{size}` is `400-800` for setting (A) and `500-1000` for (B); `{noise}` is `exp`, `gumbel` or `uniformvar1`. Each table is also saved next to its runs (`table2.md`, `table3.md`, ...). Folders ending in `_smoke` or named `smoke` hold the tests on 50 variables that the scripts run first.

## Runs behind the paper

The numbers of the paper come from runs made before `scripts/` was reorganized, in the folders below. `python scripts/lib/paper_tables.py ITEM --paper` and `python scripts/lib/plot_subproblem_sizes.py OUTPUT --paper` read them.

| Paper | Folder |
|---|---|
| Table 2, DEFT | `empirical_DEFT/fast_search/table2/{size}/{solver}` |
| Table 2, frameworks with PC | `frameworks/hcd_authors/gate_0.0001/{size}`, `frameworks/cpa_faithful/{size}`, `frameworks/capa_faithful/{size}`, `frameworks/sada_faithful_gcastle/{size}` |
| Table 2, frameworks with other subroutines | `frameworks/{varsort,icalingam,golem,grandag}/{size}/{method}` |
| Table 2, GOLEM alone | `empirical_DEFT/golem_learning_rate/{size}/10000:0.001` |
| Table 3 | `empirical_DEFT/fast_search/bnlearn/{network}-gauss-w0.25-1-10000/pc/deft_search` (DEFT), `frameworks/bnlearn/{network}-gauss-w0.25-1-10000/pc/{method}` |
| Figure 4 | as Tables 2 and 3, except DEFT from `empirical_DEFT/table2_search/{size}/pc` and `empirical_DEFT/insertion_fast/start/{network}-gauss-w0.25-1-10000` (the same groups), and CPA on (A) and (B) from `frameworks/varsort/{size}/cpa` (the same subproblems) |
| Section 5 | `empirical_DEFT/v2/{data}/{prior,textbook}` |
| Table 7 | `frameworks/graph_types/{size}/{BP,SF}-gauss-1000-{size}/pc/{method}` |
| Tables 8 to 10, DEFT | `empirical_DEFT/nongaussian/{noise}/{size}/{solver}`; with PC `frameworks/nongaussian/{size}/ER-{noise}-1000-{size}/pc/deft_search` |
| Tables 8 to 10, subroutines alone | `standalone/{noise}/{size}/{solver}` |

The other folders hold earlier experiments (validation, ablations, order-search checks, GOLEM settings); their scripts are in `legacy/scripts/`.
