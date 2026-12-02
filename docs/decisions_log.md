# Decisions log

Every deviation from the 7th-semester report, and every change to the analysis plan, is recorded here with its date and reason.
Entries are never deleted; a reversed decision gets a new entry.

| Date | Decision | Reason | Report section affected |
| --- | --- | --- | --- |
| 2026-11-23 | External test is PMRAM (after overlap screening), not Figshare or Br35H | Figshare and Br35H are source collections merged into the Kaggle set, so they are not external | 2.4.1 Performance Evaluation Metrics |
| 2026-11-23 | H1 and H3 test error counts with exact McNemar; macro-F1 differences use a paired cluster bootstrap | McNemar compares per-image correct vs wrong (accuracy), not F1 | 1.4 Hypotheses |
| 2026-11-23 | Primary protocol is a group-clean re-split (Protocol B); official split kept as secondary (Protocol A) | Published audits find most official test images have a near-duplicate or same-patient image in training | 2.4.1 Dataset Description |
| 2026-11-23 | Early stopping uses an inner validation split inside each fold; the held-out fold is only predicted | Selecting epochs on the held-out fold biases the out-of-fold probabilities the gate learns from | 2.4.1 Experimental Setup |
| 2026-11-23 | Each rule fuses each fold's single-model pair; the 5 fused test outputs are then averaged | Combiners must see test inputs of the same kind as the out-of-fold inputs they were fitted on | 2.4.1 Adaptive Fusion |
| 2026-11-23 | Global weight found by exact grid search (step 0.01, minimum OOF NLL) | With two members the weight is one number; metaheuristics add nothing | 2.4.2 Comparison with Conventional Fusion |
| 2026-11-23 | Patient IDs recovered by matching Kaggle images to Figshare; splits are by group | Removes same-patient leakage that the report listed as unavoidable | 1.5 Scope and Limitations |
| 2026-11-23 | Preprocessing: grayscale, brain crop, pad, resize; shortcut probe before and after | Image size, aspect ratio and colour mode separate classes in this dataset | 2.4.1 Preprocessing |
| 2026-11-23 | Holm correction across the 5 planned gate comparisons | Multiple comparisons were not controlled | 2.4.1 Performance Evaluation Metrics |
| 2026-11-23 | Optimizer AdamW (report: Adam); no label smoothing | Decoupled weight decay is standard; smoothing would change calibration, which H2 measures | 2.4.1 Individual Model Training |
| 2026-11-23 | Both members use torchvision IMAGENET1K_V1 weights | Same pretraining recipe, so member differences come from architecture | 2.4.1 Feature Extraction |
| 2026-12-02 | Dataset sources, versions and checksums copied from aahadit/safura-research (`configs/data_sources.yaml`) | Both studies use identical, already-verified files | 2.4.1 Dataset Description |
| 2026-12-02 | PMRAM raw set expected to hold 1,505 images, not 1,600 as its page states (found in Safura's 29 Nov 2026 run; confirm in notebook 01) | Report the real count; the external-set decision waits for overlap screening | Plan Section 4 |
| 2026-12-02 | Notebook 01 run: Kaggle v1 7,023 (5,712 / 1,311) PASS; Figshare 3,064 .mat PASS; PMRAM raw 1,505 (glioma 373, meningioma 363, no tumor 396, pituitary 373), not 1,600; BDNeuro v8 5,941 | PMRAM's real count is used from now on; the dataset page's 1,600 is not | Plan Sections 4 and 9 |
| 2026-12-02 | Source shortcut confirmed in Kaggle v1: all 1,621 glioma images are 512x512, no-tumor images come in 254 sizes, and only no-tumor images include PNG files and P/RGBA colour modes | Supports the grayscale + brain-crop + resize preprocessing and the shortcut probe (Notebook 03) | Plan Section 4.2 |
