# Baseline models

From the repository root, install `requirements.txt` and run:

```sh
python -m src.baseline
python -m unittest discover -s tests -v
```

Use `--output-dir PATH` to override `results/baseline/`.

The existing CSV contains 569 samples, 30 numeric features, no missing
values, and target counts of 212 for class 0 and 357 for class 1.
The existing stratified split in `src/data.py` supplies 341 training,
114 calibration, and 114 test samples, with random seed 42.

Logistic Regression and SVM use StandardScaler pipelines. Random Forest
uses 200 trees. All models use random seed 42; only training rows are
passed to fit, including fitting the scalers. SVM uses training-only 5-fold
sigmoid probability estimation with scaling inside each fold. No external
calibration or test rows are used for fitting or hyperparameter selection.

Each model is saved as a joblib file (including its scaler when applicable).
For each held-out split, prediction CSVs contain the original zero-based
CSV row index, true label, predicted label, confidence (maximum class
probability), and probabilities for both classes. The current SVM's predicted
label is the largest-probability class.
ROC-AUC uses the probability of target 1. Metrics are saved in metrics.csv;
classification reports are saved as JSON, including per-class precision,
recall, F1, and support. These are baseline probability estimates; the
external calibration split remains available for subsequent calibration.

Tests use the standard-library unittest runner and temporary output folders.
They check split separation, scaler statistics, artifact round trips,
probability consistency, and classification report support.

The current implementation replaces deprecated SVC(probability=True).
Historical baseline artifacts have been removed; the baseline command can
regenerate them when needed. Current experiment outputs are described below.

## Complete experiment

Only Breast Cancer Wisconsin is enabled. Run the complete experiment:

```sh
.venv/bin/python -m src.breast_cancer_experiment
```

The experiment preserves the stratified 60/20/20 split and repeats seeds
42–46. Logistic regression, random forest, gradient boosting, and SVM are
fitted only on training rows. Logistic regression sigmoid calibration uses
only calibration rows and freezes the trained classifier and scaler.

Fixed confidence thresholds are 0.00, 0.60, 0.70, 0.80, 0.90, 0.95, and 0.99.
Random forest and gradient boosting are evaluated on exactly the test cases
that the first-stage logistic regression skips. Combined systems answer all
cases; their accuracy is compared against each standalone model.

Matched coverage accepts the same number of cases from raw and calibrated
logistic regression. Selection uses confidence only, with ties broken by row
ID. This is a diagnostic comparison, not threshold tuning using test labels.
No model or operating threshold is selected from test results.

Outputs are in `results/breast_cancer/`: complete tables in `summary.txt`,
per-seed and aggregate CSVs, case-level predictions and routing, split IDs
and source hashes in `manifest.json`, and invariant checks in `checks.json`.
Four PNG plots show accuracy versus coverage, matched coverage, combined-system
accuracy, and reliability. Use `--output-dir PATH` to write elsewhere or
`--no-plots` to skip figures.

Brier score is the ordinary binary squared probability error. ECE is the
count-weighted absolute gap between mean top-label confidence and fraction
correct in ten equal-width bins. Lower Brier, log loss, and ECE are better.
Calibration and backups may worsen results; ties and losses are retained.
Accuracy on an empty accepted or skipped subset is undefined, not zero.
Summary count columns show how many splits contribute to each metric.

Standard deviations describe five overlapping splits, not independent trials
or confidence intervals. Seed 42 was inspected during earlier development;
it is not a new untouched final holdout.
