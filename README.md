# BD-29: Joint Hyperparameter and Cluster-Resource Co-Optimisation for Spark MLlib Models

Big Data Analytics (22AIE312), Amrita Vishwa Vidyapeetham.
Team: H Mohamed Aaryan (CH.SC.U4AIE24023), A Kaileshwar (CH.SC.U4AIE24031).

## Research questions
- **RQ1:** Does joint tuning beat sequential tuning under the same trial budget?
- **RQ2:** Which hyperparameters and cluster-resource settings interact?
- **RQ3:** Do cheap trials on data subsets rank configurations like full runs?

## Layout
| Path | Contents |
|---|---|
| `report/BD-29 Review 1 Report.docx` | Review 1 report |
| `configs/plan.yaml` | Experiment plan (search space, budgets, seeds) |
| `src/bd29/` | Data pipeline, trial harness, tuning strategies, analysis |
| `scripts/` | Numbered entry points, run in order from Ubuntu (WSL2) |
| `results/` | All trials (`trials.jsonl`), data checks, analysis tables and figures |
| `environment.lock` | Exact software versions used |

## Run
From Ubuntu (WSL2), in this folder:
```
bash scripts/run_all.sh
```
On Windows, `START_BD29.cmd` launches the same thing. The run resumes from `results/trials.jsonl` if stopped.

Data: HIGGS, https://archive.ics.uci.edu/dataset/280/higgs (downloaded by `scripts/04_prepare_data.sh`, not stored here).
