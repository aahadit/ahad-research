# ahad-research

Per-image gated fusion of ResNet101 and DenseNet169 for four-class brain tumor MRI
classification (glioma, meningioma, pituitary tumor, no tumor), evaluated under one
leakage-controlled protocol.

Open Notebook 00 in Colab: https://colab.research.google.com/github/aahadit/ahad-research/blob/main/notebooks/00_setup_env_check.ipynb

Author: Mohd Ahad · Supervisor: Prof. Dr. Tamanna Siddiqui · Dept. of Computer Science, AMU

## Where things live

| Place | Holds |
| --- | --- |
| This repo (GitHub) | Code, configs, notebooks, the analysis plan, the decisions log |
| `MyDrive/btgate_work/` (Google Drive) | Datasets, splits, checkpoints, logits, results |

Notebooks are thin: each one runs a setup cell, then calls functions in `src/btgate`.

## Run order

| Phase | Notebook | Status |
| --- | --- | --- |
| 0. Setup | `notebooks/00_setup_env_check.ipynb` | done 2 Dec 2026 (T4: ~11.5 min per run; full plan ~16.9 GPU-h) |
| 1. Data audit | `01_download_manifest` (done 2 Dec 2026), `02_audit_dedup_groups` (done 23 Dec 2026) | done |
| 2. Preprocessing | `03_preprocess_shortcut_probe` (done 23 Dec 2026; do not re-run), `03b_fix_headcrop` (done 23 Dec 2026) | done |
| 3. Nested folds | `04_nested_folds` (done 23 Dec 2026; do not re-run), `04b_copy_recheck` (done 23 Dec 2026) | done |
| 4-5. Tune and train members | `05_train_members` | pilot passed 23 Dec 2026; done 24 Dec 2026 (60 runs, 3.9 GPU-h) |
| 6-7. Headroom, fusion rules, freeze | `06_fit_fusion_rules` | done 24 Dec 2026; rules frozen |
| — | **Freeze: git tag `plan-frozen`** | — |
| 8. Open the test | `07_open_test_once` | done 25 Dec 2026; H1, H2, H3 not supported |
| 9. External test | dropped: public candidates are copies of Kaggle images | - |
| 10. Explain and cost | `08_explain_and_cost` | done 25 Dec 2026 |
| 11. Write-up | `09_figures_tables` | done 25 Dec 2026; figures also in `paper/figures/` |
| Follow-up (exploratory) | `10_followup` | done 27 Dec 2026, plan in `docs/followup_plan.md`, results in the decisions log |

## Rules

1. Test and external labels are used for scoring only by `07_open_test_once`, after the `plan-frozen` tag.
2. Every change to the plan is dated in `docs/decisions_log.md` with its reason.
3. Every reported number must trace to a file saved in `MyDrive/btgate_work/` (test results: `evaluation/`).
