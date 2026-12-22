# Scripts that reproduce docs/TMLR_2027_DEFT.pdf

Run every script from the `DEFT` folder, detached, for example `nohup bash scripts/table2.sh > runs/paper/table2.log 2>&1 &`. Every run uses one thread and the CPU only. Finished runs are skipped when a script is started again. The header of each script lists its options and output folders.

| Paper | Script | Runs | Results |
|---|---|---|---|
| Table 5, datasets | `scripts/data.sh` | data generators | `data/` |
| Table 2, ER graphs, five solvers | `scripts/table2.sh` | DEFT, HCD, CPA, CAPA, SADA and each solver alone | `runs/paper/table2/` |
| Table 3, bnlearn networks, PC | `scripts/table3.sh` | DEFT, HCD, CPA, CAPA, SADA | `runs/paper/table3/` |
| Table 4, order-search rounds | `scripts/table4.sh` | nothing: reads DEFT + PC from Tables 2 and 3 | `runs/paper/table4.md` |
| Figure 4, subproblems | `scripts/figure4.sh` | nothing: reads the PC runs of Tables 2 and 3 | `runs/paper/figure4/` |
| Section 5, PC with prior knowledge | `scripts/prior_knowledge.sh` | DEFT + PC with and without prior knowledge | `runs/paper/prior_knowledge/` |
| Table 7, BP and SF graphs, PC | `scripts/table7.sh` | DEFT, HCD, CPA, CAPA, SADA | `runs/paper/table7/` |
| Tables 8 to 10, non-Gaussian noise | `scripts/tables8_10.sh` | DEFT and each solver alone | `runs/paper/tables8_10/` |
| Ablation, components of DEFT (not in the paper yet) | `scripts/ablation_components.sh` | DEFT with PC: full, walks only, no order search, singleton groups; Table 2 data (ER (A), (B)) | `runs/paper/ablation_components/` |
| Ablation, scalability in d (not in the paper yet) | `scripts/scalability.sh` | DEFT's and HCD's decompositions alone, d = 100 to 2000: time and subproblem sizes | `runs/paper/scalability/`, `runs/paper/scalability_hcd/` |

Order: `data.sh` first. Then `table2.sh`, `table3.sh`, `prior_knowledge.sh`, `table7.sh` and `tables8_10.sh` in any order. `table4.sh` and `figure4.sh` come after Tables 2 and 3. `RUNS=folder` moves all results (default `runs/paper`).

Each script ends by printing its table in markdown (`scripts/lib/paper_tables.py`). The same tables from the runs behind the paper, made before this folder was reorganized: `python scripts/lib/paper_tables.py {table2,table3,table4,table7,tables8_10,prior_knowledge} --paper`, and `python scripts/lib/plot_subproblem_sizes.py OUTPUT --paper` for Figure 4.

## Differences from the paper

- **Table 2, solvers alone:** the paper reports the values of the original paper (`docs/DEFT.pdf`) for PC, ICALiNGAM, Varsort and GraN-DAG alone. `table2.sh` runs them again (parts `alone` and `pc_alone`). GOLEM alone is our run in both.
- **Table 2, GOLEM in the frameworks:** a run stops after 2 hours (`GOLEM_TIMEOUT`); some CPA and CAPA runs give no result within that limit, as in the footnote. In the paper's runs, the first attempt had 12 hours and the rest 2 hours; every finished run took less than 1.5 hours.
- **Table 3, HCD on Munin:** the runtime in the paper leaves out datasets 6 and 7; `paper_tables.py` prints that number in an extra line.
- **Section 5:** the numbers use the earlier order search (`--insertion_rounds 0`) and, for Link, edge weights 0.5 to 2 (`data/link-gauss-10000`), as in the paper's runs.
- **Table 8, GOLEM alone:** the paper reports the runs finished at the time (4 graphs, (A) with exponential noise). `tables8_10.sh` runs all of them.

## Folders

- `scripts/lib/`: the run scripts that the scripts above call; each can also be run on its own (see its header).
- `legacy/scripts/`: scripts of earlier experiments, not needed for the paper (validation, ablations, order-search checks, GOLEM settings). Their results stay in `runs/`.
