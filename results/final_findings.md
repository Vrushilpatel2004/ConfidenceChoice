# ConfidenceChoice — final findings and presentation handoff

Verified on November 27, 2026. This report describes the saved experiments, including ties and worse outcomes. No best threshold, calibration method, or model was selected using test results.

## Run and verify

From the extracted project root, using Python 3.13 (verified with Python 3.13.2):

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.experiment
```

The final run command is `.venv/bin/python -m src.experiment`. It runs all three datasets, writes their results, audits saved predictions/routing, and creates comparison CSVs. No dataset download is needed: the input data are included.

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m src.comparison
```

The test suite currently has **31 passing tests**. The second command audits and rebuilds comparisons without retraining. See [test output](breast_cancer/tests.txt), [comparison audit](comparison/audit.json), [comparison metadata](comparison/metadata.json), [pinned dependencies](../requirements.txt), and [technical documentation](../docs/baseline.md).

## Datasets and protocol

| Dataset | Rows / features | Class meanings and counts | Train / calibration / test |
| --- | --- | --- | --- |
| Breast Cancer Wisconsin Diagnostic | 569 / 30 | 0 = malignant (212); 1 = benign (357) | 341 / 114 / 114 |
| Pima Indians Diabetes | 768 / 8 | 0 = no diabetes (500); 1 = diabetes (268) | 460 / 154 / 154 |
| UCI Banknote Authentication | 1,372 / 4 | 0 = genuine (762); 1 = forged (610) | 822 / 275 / 275 |

Every dataset uses the original stratified 60/20/20 procedure with split/model seeds **42, 43, 44, 45, 46**. Integer rounding explains the exact counts above. Splits have disjoint row IDs; every model is evaluated on the same test rows within each seed. Exact row IDs, data hashes, feature names, class counts, and software versions are in the [Breast Cancer manifest](breast_cancer/manifest.json), [Pima manifest](pima/manifest.json), and [Banknote manifest](banknote/manifest.json).

Pima zeros in glucose, diastolic blood pressure, triceps skinfold thickness, insulin, and BMI are converted to missing values. The resulting missing counts are **5, 35, 227, 374, and 11**, respectively. Zero pregnancies stay valid. Median imputation is fitted inside every Pima model pipeline; scaling is fitted inside logistic regression and SVM pipelines. Both preprocessing steps are inside each SVM CV training fold. No imputation or scaling is fitted on calibration or test data. Evidence: [Pima manifest](pima/manifest.json), [Pima fitted-statistic checks](pima/checks.json), [loader](../src/data.py), [model pipelines](../src/baseline.py), and [fold-local regression tests](../tests/test_multidataset.py).

Banknote was downloaded directly from the [official UCI file](https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt). Attribution: Lohweg, V. (2012), *Banknote Authentication*, UCI Machine Learning Repository, DOI: 10.24432/C55P57, CC BY 4.0. The raw file SHA-256 is `d0539aaed2139ba7a587b3e34fb345ce503ff7d5d33dbf9912d8e195ce425cb9`. The numeric codes were not changed. UCI describes genuine/forged specimens but does not explicitly map numeric class codes in its variable table; the 0 = genuine / 1 = forged interpretation follows the LMU KOSMOS loader documentation. That interpretation and its source are explicitly recorded in [Banknote provenance](../data/banknote_source.json).

Model settings are fixed: standardized logistic regression (`max_iter=2000`); random forest (200 trees); gradient boosting (100 estimators, learning rate 0.1, depth 3); and standardized SVM with five-fold training-only sigmoid probability estimation. External sigmoid calibration applies only to logistic regression, using calibration rows and a frozen fitted base pipeline. Backups train on **all training rows**, not on rejected test cases. Full parameters and preprocessing settings are in [Breast Cancer settings](breast_cancer/settings.json), [Pima settings](pima/settings.json), and [Banknote settings](banknote/settings.json).

Confidence thresholds are fixed at **0.00, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99**. Threshold 0.00 is the all-answer baseline. Matched-coverage targets are **0.60, 0.70, 0.80, 0.90, 0.95, 1.00**.

## Metric definitions

- **Confidence:** the largest class probability, `max(predict_proba)`. In binary classification, this is `max(p, 1-p)` for `p = P(class 1)`.
- **Acceptance rule:** answer when confidence **>= threshold**; skip otherwise. At binary threshold 0.80, the middle region `0.20 < p < 0.80` is rejected.
- **Coverage:** accepted cases divided by all test cases. **Selective accuracy:** correct first-model predictions divided by accepted cases. This is distinct from full-test accuracy.
- **Skipped-case accuracy:** each model's correct predictions on the exact skipped subset divided by the subset size. The backup uses the first model's routing mask.
- **Combined accuracy:** `(accepted correct + backup correct on routed cases) / test size`. The combined system answers every test case, so system coverage is 100%.
- **Recovered errors:** skipped cases where the first model is wrong and the backup is right. **Introduced errors:** skipped cases where the first model is right and the backup is wrong. Net change in correct answers is recovered minus introduced errors.
- **Brier score:** mean squared error between `P(class 1)` and the binary label. **Log loss:** mean negative natural log probability of the true class. Lower is better for both.
- **ECE:** top-label expected calibration error across ten equal-width confidence bins: the count-weighted absolute gap between each bin's mean confidence and fraction correct. Lower is better; this does not measure every class's calibration separately.
- **Matched coverage:** raw and calibrated LR each accept exactly `floor(target * test_size + 0.5)` highest-confidence cases, with ties broken by original row ID. Counts match, but accepted identities may differ. No labels are used to select cases. This is a diagnostic comparison, not an operating threshold fitted on test data.
- **Means and SDs:** per-seed metrics averaged within each dataset; sample SD uses `ddof=1`. Difference SDs are computed after subtracting paired values within the same seed. They are not differences of separate SDs. Undefined subset accuracy remains blank/NaN; `*_count` identifies contributing seeds, and `seed_count` identifies all seeds.

Definitions and verification: [evaluation](../src/evaluation.py), [abstention](../src/abstention.py), [cascade accounting](../src/cascade.py), [saved-output auditor](../src/audit.py), and [comparison metadata](comparison/metadata.json).

## Actual findings

### 1. Standalone performance varies by dataset

Mean full-test accuracy ± sample SD across five seeds; entries are percentages:

| Model | Breast Cancer (%) | Pima (%) | Banknote (%) |
| --- | --- | --- | --- |
| Logistic regression (raw) | 96.84 ± 1.47 | 77.40 ± 4.14 | 97.67 ± 0.71 |
| Logistic regression (calibrated) | 96.67 ± 1.69 | 77.27 ± 3.84 | 97.89 ± 0.70 |
| Random forest | 95.79 ± 1.69 | 75.58 ± 2.74 | 99.64 ± 0.00 |
| Gradient boosting | 95.26 ± 1.59 | 75.32 ± 4.26 | 99.78 ± 0.20 |
| SVM | 96.32 ± 1.57 | 76.75 ± 2.88 | 100.00 ± 0.00 |

Breast Cancer and Pima have stronger raw logistic regression means than either tree backup alone. Banknote is easier for the tested nonlinear models: SVM answers all cases correctly on these five splits. That observed 100% is not a generalization guarantee, particularly given the duplicate-row limitation below. The calibrated LR result is not automatically superior.

Exact supporting table: [standalone_accuracy.csv](comparison/standalone_accuracy.csv), filtered by `dataset` and `model`. Every seed's counts are in [Breast Cancer full coverage](breast_cancer/full_coverage.csv), [Pima full coverage](pima/full_coverage.csv), and [Banknote full coverage](banknote/full_coverage.csv).

### 2. Calibration improves Banknote metrics but is mixed elsewhere

Five-seed means; smaller Brier/log loss/ECE is better:

| Dataset | LR variant | Brier score | Log loss | ECE (10 bins) |
| --- | --- | --- | --- | --- |
| Breast Cancer | raw | 0.028365 | 0.106249 | 0.036644 |
| Breast Cancer | calibrated | 0.030427 | 0.116814 | 0.039320 |
| Pima Diabetes | raw | 0.153336 | 0.468938 | 0.063996 |
| Pima Diabetes | calibrated | 0.153370 | 0.469145 | 0.056598 |
| Banknote | raw | 0.014306 | 0.057978 | 0.035468 |
| Banknote | calibrated | 0.013184 | 0.046818 | 0.028016 |

Breast Cancer calibration worsens all three probability metrics. Pima calibration improves ECE but slightly worsens Brier and log loss; full-test accuracy also falls slightly. Banknote improves all three probability metrics and slightly improves LR accuracy. These descriptive differences do not establish statistical significance or justify selecting a setting from the test set.

Exact supporting table, including SDs: [calibration_metrics.csv](comparison/calibration_metrics.csv), filtered by `dataset` and `variant`. Per-seed evidence: [Breast Cancer](breast_cancer/calibration_metrics.csv), [Pima](pima/calibration_metrics.csv), [Banknote](banknote/calibration_metrics.csv).

### 3. Abstention can improve accepted-case accuracy while backups worsen the system

The existing **0.80** threshold is an illustration, not a selected optimum. Raw LR first, five-seed means; GB = gradient boosting and RF = random forest:

| Dataset | First-model coverage | Accepted-case accuracy | LR → GB total accuracy | LR → RF total accuracy |
| --- | --- | --- | --- | --- |
| Breast Cancer | 92.81% | 98.13% | 95.61% | 96.32% |
| Pima Diabetes | 52.73% | 89.54% | 76.49% | 76.23% |
| Banknote | 94.47% | 100.00% | 99.85% | 99.78% |

Compared with raw LR alone, the raw LR→RF system at 0.80 changes accuracy by **−0.53 percentage points** on Breast Cancer, **−1.17 points** on Pima, and **+2.11 points** on Banknote. Across the five seeds, its wins/ties/losses against raw LR are **1/1/3**, **1/0/4**, and **5/0/0**, respectively. Banknote routing improves LR but still trails standalone SVM's observed 100%. More confident accepted predictions do not mean skipped cases are better handled by another model.

Exact evidence: [selective_accuracy.csv](comparison/selective_accuracy.csv), [combined_accuracy.csv](comparison/combined_accuracy.csv), and [standalone_differences.csv](comparison/standalone_differences.csv). Filters: `variant=raw`, `threshold=0.80`; use `backup=random_forest` and `standalone_model=logistic_regression` for the stated differences/outcomes. The difference table also compares every system against all other standalone models.

At threshold 0.99, both Pima variants have defined selective accuracy in only **3 of 5 seeds**. Their conditional 100% accuracy accompanies mean answered counts of **0.8 raw** and **0.6 calibrated** cases out of 154. This is very low coverage, not a broadly accurate answering system. Source: [selective_accuracy.csv](comparison/selective_accuracy.csv), `dataset=pima`, `threshold=0.99`; inspect `answered_mean`, `selective_accuracy_count`, and `seed_count`.

### 4. Matched coverage retains ties and worse outcomes

At the fixed target coverage 0.90, using RF as backup, the table shows paired calibrated-minus-raw **combined-system** differences. Values after ± are sample SDs in percentage points:

| Dataset | Actual matched coverage | Calibrated minus raw system accuracy (pp) | Wins/ties/losses |
| --- | --- | --- | --- |
| Breast Cancer | 90.35% | +0.18 ± 0.39 | 1/4/0 |
| Pima Diabetes | 90.26% | -0.39 ± 1.27 | 1/3/1 |
| Banknote | 90.18% | +0.07 ± 0.16 | 1/4/0 |

These are small, mixed changes. At target 0.80, the Banknote and Breast Cancer combined systems tie for all five seeds with either backup; the Pima RF system has four ties and one loss after calibration. At target 0.95, Breast Cancer RF has four ties and one loss. There is no universal calibration or routing improvement.

Exact supporting files: [matched_paired_summary.csv](comparison/matched_paired_summary.csv), filtered by `target_coverage` and `backup`; [matched_pairs.csv](comparison/matched_pairs.csv) contains the seed pairs. [matched_coverage.csv](comparison/matched_coverage.csv) supplies raw/calibrated mean levels and SDs, keeping datasets separate.

## One routing example: Breast Cancer, seed 42, raw LR, threshold 0.80, RF backup

Of 114 test cases, LR accepts **103** and gets **102** right: **90.35% coverage**, **99.03% accepted-case accuracy**. It skips 11 cases. On those same 11 cases, LR would get **10** right, whereas RF gets **7** right.

```text
combined correct = accepted correct + routed backup correct
                 = 102 + 7 = 109
combined accuracy = 109 / 114 = 95.61%
raw LR alone      = 112 / 114 = 98.25%
recovered − introduced = 1 − 4 = −3 correct answers
```

The exact skipped row IDs are `363, 541, 537, 41, 526, 340, 542, 385, 291, 205, 128`. Case **541** is recovered: its true label is 1, raw LR predicts 0 with confidence 0.630069 (<0.80), and RF predicts 1. RF introduces errors on cases **363, 41, 385, 128**, where LR was correct.

Exact aggregate row: [breast_cancer/cascade_thresholds.csv](breast_cancer/cascade_thresholds.csv), `seed=42`, `variant=raw`, `threshold=0.80`, `backup=random_forest`. Exact membership: [routing.csv](breast_cancer/routing.csv), `seed=42`, `variant=raw`, `policy=threshold`, `setting=0.80`, `accepted=False`. Labels, probabilities, and predictions: [test_predictions.csv](breast_cancer/test_predictions.csv), matched by `seed` and `sample_index`.

## Saved artifacts and checks

Each dataset folder has 14 CSV tables, four PNG plots, `summary.txt`, case-level `test_predictions.csv` and `routing.csv`, complete parameters in `settings.json`, data/source hashes and split IDs in `manifest.json`, and runtime checks in `checks.json`. The prediction/routing files are among the 14 CSVs, not additional counts. The saved auditor recomputes metrics, subset identities, and aggregate statistics and writes `audit.json`/`audit.txt`. The latest full test log is saved as `tests.txt` in each dataset folder.

| Dataset | Prediction rows (seed/case pairs) | Routing rows | Plots | Audit |
| --- | --- | --- | --- | --- |
| Breast Cancer | 570 | 14,820 | 4 | [passed](breast_cancer/audit.json) |
| Pima | 770 | 20,020 | 4 | [passed](pima/audit.json) |
| Banknote | 1,375 | 35,750 | 4 | [passed](banknote/audit.json) |

Plot links:

| Dataset | Accuracy–coverage | Matched coverage | Combined versus standalone | Reliability |
| --- | --- | --- | --- | --- |
| Breast Cancer | [plot](breast_cancer/accuracy_coverage.png) | [plot](breast_cancer/matched_coverage.png) | [plot](breast_cancer/cascade_accuracy.png) | [plot](breast_cancer/reliability.png) |
| Pima | [plot](pima/accuracy_coverage.png) | [plot](pima/matched_coverage.png) | [plot](pima/cascade_accuracy.png) | [plot](pima/reliability.png) |
| Banknote | [plot](banknote/accuracy_coverage.png) | [plot](banknote/matched_coverage.png) | [plot](banknote/cascade_accuracy.png) | [plot](banknote/reliability.png) |

The eight comparison CSVs are [standalone accuracy](comparison/standalone_accuracy.csv), [selective accuracy](comparison/selective_accuracy.csv), [combined accuracy](comparison/combined_accuracy.csv), [differences against standalone models](comparison/standalone_differences.csv), [calibration metrics](comparison/calibration_metrics.csv), [matched levels](comparison/matched_coverage.csv), [matched seed pairs](comparison/matched_pairs.csv), and [paired summaries](comparison/matched_paired_summary.csv). [Metadata](comparison/metadata.json) records units, signs, counts, and input hashes; [comparison audit](comparison/audit.json) covers all three datasets. No dataset pooling is used.

The 31 tests cover loaders and checksums, valid/invalid zero handling, exact stratified splits, fitting-row restrictions, SVM fold-local preprocessing, frozen calibration, threshold values immediately below/at/above a cutoff, matched ties/counts, empty subsets, recovered/introduced errors, paired SDs, and detection of corrupted saved counts or case IDs. See [tests](../tests/) and [latest log](breast_cancer/tests.txt).

## Limitations and unresolved issues

1. **Overlapping small benchmark splits.** The five random splits reuse observations; SDs are descriptive, not independent-trial confidence intervals. The Breast Cancer seed-42 test was examined earlier during development. No untouched prospective or external validation set is claimed. Evidence: each dataset's `manifest.json` split IDs and [comparison metadata](comparison/metadata.json).
2. **Banknote duplicates.** The official file contains **24 exact duplicate feature/target rows**. Identical feature vectors appear in train and test for **6, 5, 2, 4, and 6 distinct vectors** for seeds 42–46. Row IDs remain disjoint. The original row-based protocol is retained and no deduplicated/group-split sensitivity study was performed. This limits interpretation of the perfect SVM score. Evidence: [Banknote manifest](banknote/manifest.json) and [Banknote checks](banknote/checks.json).
3. **Imputation and calibration uncertainty.** Pima has 374 missing insulin measurements after zero replacement. Median imputation is an explicit modeling assumption; sigmoid calibration has only one small calibration split per seed. Calibration may improve one metric while worsening another. Evidence: [Pima manifest](pima/manifest.json), [settings](pima/settings.json), and [calibration results](comparison/calibration_metrics.csv).
4. **Coverage has a cost.** High selective accuracy can come from answering very few cases. Skipped cases are unresolved in abstention-only results. Backups answer them in the combined system but may introduce errors. No human-review workflow, cost model, latency advantage, or guarantee of safe use is established. Evidence: [selective results](comparison/selective_accuracy.csv), [combined results](comparison/combined_accuracy.csv), and the exact routing example above.
5. **Matched coverage is diagnostic.** Top-k selection uses unlabeled test scores to match counts. It does not produce a deployment threshold. No threshold or model was selected as optimal; any later operating choice needs a separately specified objective and development-only selection protocol. Evidence: [settings](breast_cancer/settings.json) and [comparison metadata](comparison/metadata.json).
6. **Banknote semantic-label provenance.** The numeric class interpretation is recorded with its basis rather than incorrectly attributed as an explicit UCI mapping. Numeric targets are preserved. See [banknote_source.json](../data/banknote_source.json).
7. **Environment and handoff scope.** Code and tests were verified in the existing Python 3.13.2 environment with pinned dependencies; a fresh dependency installation on another machine has not been tested. The ZIP contains the current working-tree implementation, including local changes not yet pushed to GitHub. It includes the existing `data/train_bad.csv` because all project data were requested, but that file is not loaded by this three-dataset experiment; see the [loader registry](../src/data.py).

There are no known failing implementation checks in this handoff. The limitations above remain part of the interpretation. The accompanying archive is `ConfidenceChoice_Final.zip`; it contains source, tests, data, results (including this report), README, pinned requirements, and existing project documentation, without environments, Git metadata, caches, or temporary files.
