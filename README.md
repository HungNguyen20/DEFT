# DEFT
This repository contains code for paper "Scalable Causal Discovery via Vertical Partitioning of Data Features" -- under review


### Instruction to create runtime
Following these steps:
1. Make sure you have conda ready
2. Using conda, create an R-supported python environment
   ```bash
   conda create -n rpy r-essentials r-base python=3.10
   ```
3. Activate the environment, and install the following package:
   ```bash
   pip install GPy
   pip install igraph
   pip install cdt bnlearn
   pip install causal-learn gcastle CausalDisco
   ```
4. Pytorch is automatically    installed when you install bnlearn, but it can be of the wrong cuda version if you are using a GPU engine. So, reinstall it from the Pytorch official website if needed.
5. You will find in the legacy folder, the zip file **prepare-r.r**. You either let the content be
   ```Rscript
   install.packages("BiocManager", repos="http://cran.us.r-project.org")
   BiocManager::install('pcalg')
   ```
   or (try this first and the above second if this one fails)
   ```Rscript
   install.packages('pcalg_2.7-12.tar.gz', repos = NULL, type="source")
   ```
   And then run
   ```bash
   Rscript prepare-r.r
   ```
   Make sure to comfirm that the code is successfully processed as followed in the terminal:
   ```bash
    ** installing vignettes
    ** testing if installed package can be loaded from temporary location
    ** checking absolute paths in shared objects and dynamic libraries
    ** testing if installed package can be loaded from final location
    ** testing if installed package keeps a record of temporary installation path
    * DONE (pcalg)
   ```

### Instruction to run code
Run every command from the root folder of this repository. All experiments run on CPUs only, with one thread per run.

**1. Data.** Generate every dataset of the paper (Table 5) in `data/`:
```bash
bash scripts/data.sh
```

**2. A single run of practical DEFT.** For example, with PC on the first graph of setting (A):
```bash
python empirical_DEFT.py --solver pc \
    --data_path data/ER-gauss-1000-400-800/0/data.csv \
    --groundtruth_path data/ER-gauss-1000-400-800/0/groundtruth.csv \
    --out_dir runs/example
```
`--solver` selects the subroutine; the paper uses `pc`, `varsort`, `icalingam`, `golem` and `grandag`. The output folder receives `graph.csv` (the learned graph), `groups.csv` (groups and parent groups) and `result.json` (scores, runtime and statistics). `python empirical_DEFT.py --help` lists all options; the defaults are those of the paper.

**3. The experiments of the paper.** One script per table or figure, each running every method of that table and ending with the table itself:

| Paper | Command |
|---|---|
| Table 2: Erdős–Rényi graphs, five subroutines | `bash scripts/table2.sh` |
| Table 3: bnlearn networks | `bash scripts/table3.sh` |
| Table 4: order-refinement rounds (after Tables 2 and 3) | `bash scripts/table4.sh` |
| Figure 4: subproblems (after Tables 2 and 3) | `bash scripts/figure4.sh` |
| Section 5: PC with prior knowledge | `bash scripts/prior_knowledge.sh` |
| Table 7: bipartite and scale-free graphs | `bash scripts/table7.sh` |
| Tables 8 to 10: non-Gaussian noise | `bash scripts/tables8_10.sh` |

Results go to `runs/paper/`. The experiments take hours to days, so run them detached, for example:
```bash
mkdir -p runs/paper && nohup bash scripts/table2.sh > runs/paper/table2.log 2>&1 &
```
Finished runs are skipped when a script is started again, and runs stop after 24 hours. The header of each script lists its options, such as `JOBS` (parallel runs) and `GRAPHS` (datasets). See `scripts/README.md` for the output folders and the differences from the paper. The scripts run HCD from `HCD/`, the code published by its authors (commit `c4cd59d`), unchanged.

**4. Theoretical DEFT and the original baselines.**
```bash
bash run_bash.sh
```
The bash file is reading-friendly. Make sure the data exists in data/ and the folder res/ is created in advance.

### Machine used for the paper
Two Intel Xeon E5-2640 v3 processors (2.60 GHz, 16 cores and 32 threads in total), 125 GiB of memory, Ubuntu 22.04.3. Python 3.10.20, NumPy 2.2.5 (MKL), SciPy 1.15.3, scikit-learn 1.7.2, PyTorch 2.11.0, python-igraph 1.0.0, gCastle 1.0.4 and CausalDisco 0.3.0.
