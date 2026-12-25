# Follow-up analyses after the test (notebook 10)

**Written 25 December 2026, after the test was opened (notebook 07) and before any number below was computed.**
Everything here is EXPLORATORY. It cannot change the decisions on H1, H2 and H3, it has intervals (95%, bootstrap over units) but no p-values, and it is reported whatever it shows. No network is trained; only the saved predictions of notebook 05 are used.

Reason: a review of the paper draft found three statements that the main analysis does not test.

## A. Equal numbers of networks

*Statement in the draft:* averaging five trainings of one network removes more errors than fusing one pair. That compares five networks with two.

- Predicted probabilities are averaged with equal weights over 1, 2, 3, 4 and 5 networks, for three kinds of group: ResNet101 only, DenseNet169 only, and mixed (as balanced as possible). The members of a group always come from different inner folds, so all groups have seen equally varied training data. The error of a size is the mean over all possible groups.
- The ten networks together, and the pairs as they were trained (both networks from the same inner fold), are shown as well.
- **Main contrast:** two networks, mixed group minus the mean of the two single-type groups.
- **Reading:** if the whole interval is below zero, mixing the two architectures adds something that repeating one does not. If it contains zero, no such advantage was found, and the paper says only that errors fall with the number of networks.

## B. Wider tuning of the gate

*Problem:* notebook 06 chose the shortest training allowed (25 epochs) for the gate in four of five rounds, so the best setting may lie outside the grid.

- The gate and the MLP stacker are fitted again on the same out-of-fold predictions, with the same code, folds and restarts, and a wider grid (1 to 200 epochs, weight decay up to 10; `configs/followup.yaml`). If the cross-validated loss of the gate is not lower than that of soft voting, soft voting is used in that round.
- **Main contrast:** errors of the re-tuned gate minus soft voting, average of five pairs. Also for one trained pair, and against the planned gate.
- **Reading:** if the whole interval is below zero, the planned gate was held back by its tuning, and the paper says so. Otherwise tuning does not explain the main result.

## C. Do the probabilities show which network is right?

*Statement in the draft:* the gate fails because class probabilities do not show whether a network's confidence is justified.

- Cases: one trained pair, one test image, exactly one network right. Rules that pick a network are fitted on the out-of-fold cases of the same round only: logistic regression on the eight log-probabilities, and gradient boosting. Two rules need no such fit: the network with the higher confidence, and always the network that was right more often out of fold.
- **Main number:** share of cases in which the logistic rule picks the right network.
- **Reading:** if its interval lies above 50% and it also beats the fixed preference (interval of the difference above zero), the probabilities do carry a usable signal, and the paper's explanation is changed. Otherwise the explanation is supported, though not proven.
