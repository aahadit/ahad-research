# Analysis plan

**Status: APPROVED and FROZEN, version 1, 24 December 2026.** Approved by the supervisor, Prof. Dr. Tamanna Siddiqui (reported by Mohd Ahad on 24 December 2026), before any network was trained; git tag `analysis-plan-v1`. This file is not edited any more. Any later change goes into `decisions_log.md` with a date and a reason.

## 1. Question

ResNet101 and DenseNet169 are fine-tuned separately. A small gate (8 → 16 → 2, 178 parameters) reads their eight class probabilities and chooses, for each image, how much weight each network gets. Is this better than simpler ways of combining the same two networks?

- **H1, accuracy.** The gate makes fewer errors than soft voting and than the best fixed weight.
- **H2, calibration.** After temperature scaling of both, the gate has a lower Brier score than soft voting.
- **H3, form of the rule.** The gate makes fewer errors than a logistic-regression stacker (36 parameters) and an MLP stacker of similar size (173 parameters).

## 2. Data

- Kaggle Brain Tumor MRI v1: 6,996 of 7,023 images; 27 excluded for doubtful labels (`removed_images.csv`).
- 628 units, after a copy re-check on the final images (notebook 04b). A unit is one patient, or one image with all its copies, and is never divided between training and testing.
- The official test folder is not used: 1,300 of its 1,307 kept images share a unit with the training folder.
- No external test: three public candidates (PMRAM, BDNeuro-MRI v8, Mendeley 82mtzd8x72) are mostly copies of Kaggle images. This is reported as a finding and as a limitation.
- Every image is preprocessed the same way: grayscale, head crop (version 2), square, 256 × 256, intensity standardised.

## 3. Design: nested cross-validation by unit

1. Five outer rounds. Each round tests one fifth of the units; every image is tested exactly once.
2. In each round the other four fifths are divided into five inner folds. Each network is trained five times and predicts the inner fold it did not see (out-of-fold predictions).
3. Early stopping uses a separate 12% of each inner training part.
4. All fusion rules and temperatures are fitted on the round's out-of-fold predictions. Their own settings are chosen by cross-validation by unit within those predictions.
5. A test image is predicted by the round's five ResNet101 and DenseNet169 pairs. Each rule fuses each pair, and the five fused outputs are averaged. Single networks are averaged over the same five models.
6. No test score is computed until all rules are fitted for all five rounds and tagged `plan-frozen`.

## 4. Networks

ImageNet weights (`IMAGENET1K_V1`), head 256 → 4 with dropout 0.3, cross-entropy without label smoothing, AdamW (weight decay 1e-4), batch 32, 224 × 224 crops. Stage 1: head only, 3 epochs. Stage 2: last two stages of the backbone, at most 25 epochs, stop after 5 epochs without improvement.

**Only the backbone learning rate is tuned**, 1e-4 or 3e-4, separately for each network and each round: both are run on the round's first inner fold, and the lower validation loss wins. Test images of a round never influence its choice. Total: 50 runs plus 10 extra for tuning = 60 runs, 3 to 7 GPU-hours as measured in the pilot.

## 5. Methods compared

Each network alone; best single network (chosen on out-of-fold predictions in each round); soft voting; best fixed weight; confidence weighting; logistic-regression stacker; MLP stacker; **the gate**. Each is reported before and after temperature scaling.

## 6. Main analysis

All 6,996 test predictions are pooled.

- **Test.** For each comparison, errors are summed per unit and compared with a two-sided sign-flip test that swaps the two methods for whole units (100,000 draws). McNemar's test, named in the report, treats images as independent, which they are not here; it is reported as well but does not decide.
- **Interval.** 95% bootstrap interval (10,000 resamples of whole units).
- **Six planned comparisons, Holm-corrected together:** errors of the gate against soft voting, best fixed weight, logistic regression, MLP and best single network; Brier score of the gate against soft voting.
- **Decision.** A hypothesis is supported only if every comparison it names favours the gate with Holm-adjusted p < 0.05. Otherwise it is reported as not supported, with the difference and its interval.
- **Detectable difference** (simulation on the real units, notebook 04b, before correction for several comparisons): a true gain of 1 percentage point is found with a probability of 0.60 to 1.00, and one of 0.5 points with 0.19 to 0.70, depending on how often the methods disagree and how alike images of one unit are.
- **"No relevant difference"** is claimed only if the whole 95% interval lies within ±0.5 percentage points of accuracy.

## 7. Secondary analyses (described, not used to decide)

1. **Tumor classes only.** The "no tumor" images come from other sources and other MRI sequences, and simple image statistics still separate them from tumors. All comparisons are therefore repeated on glioma, meningioma and pituitary images traced to one source (Figshare), with probabilities rescaled to three classes.
2. Each unit counted once, so that images with many copies do not dominate.
3. Macro-F1, MCC, per-class recall and precision, AUROC, NLL, ECE (15 bins), reliability diagrams, results per round.
4. Headroom: how often exactly one network is right; how much an ideal chooser could gain.
5. Gate behaviour: distribution of its weights. If their standard deviation is below 0.02, the gate is reported as equivalent to a fixed weight.
6. Grad-CAM for each network with a randomisation check, overlap with tumor masks, and computing cost.

## 8. Known limits

One public collection; 2-D slices; patients known only for images matched to Figshare; some no-tumor images show visible abnormalities, come from other scan types (including CT) or keep a thin frame line after cropping; the five rounds share training data, so the test describes these trained models rather than all possible retrainings; one training repetition per fold.

## 9. Points approved

- [x] Nested cross-validation instead of the official test folder
- [x] No external test
- [x] The three hypotheses and the decision rule in section 6
- [x] The ±0.5 point margin
- [x] Tuning limited to the learning rate
