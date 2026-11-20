"""Breast Cancer baseline, calibration, abstention, and backup experiment.

Run: python -m src.breast_cancer_experiment
"""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

from .abstention import summarize_abstention
from .baseline import build_models
from .calibration import calibrate_model
from .cascade import matched_coverage_mask, summarize_cascade
from .data import load_data, load_dataset
from .evaluation import probability_metrics, reliability_bins


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "results" / "breast_cancer"
SEEDS = (42, 43, 44, 45, 46)
THRESHOLDS = (0.0, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99)
MATCHED_COVERAGES = (0.60, 0.70, 0.80, 0.90, 0.95, 1.00)
BACKUPS = ("gradient_boosting", "random_forest")


def build_breast_cancer_models(seed):
    """Reuse all existing baselines, adding one fixed gradient boosting model."""
    models = build_models(random_state=seed)
    models["gradient_boosting"] = GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=3, random_state=seed
    )
    return models


def aggregate(frame, keys, metrics):
    """Mean/sample SD plus nonempty counts; never treat undefined as zero."""
    result = frame.groupby(keys, sort=False)[metrics].agg(["mean", "std", "count"])
    result.columns = [f"{metric}_{stat}" for metric, stat in result.columns]
    return result.reset_index()


def _format_table(frame, columns):
    return frame[columns].to_string(index=False, na_rep="N/A", float_format=lambda x: f"{x:.4f}")


def _summary_text(frames):
    full, full_summary = frames["full_coverage"], frames["full_coverage_summary"]
    fixed, fixed_summary = frames["cascade_thresholds"], frames["cascade_thresholds_summary"]
    matched = frames["matched_coverage"]
    calibration = frames["calibration_metrics_summary"]
    matched_summary = aggregate(matched, ["target_coverage", "variant", "backup"],
                                ["first_coverage", "accepted_accuracy", "first_skipped_accuracy",
                                 "backup_skipped_accuracy", "combined_accuracy"])
    return (
        "ConfidenceChoice | Breast Cancer Wisconsin Diagnostic only\n"
        "Protocol: stratified 341/114/114 train/calibration/test; seeds 42–46.\n"
        "Every base model is fitted on all 341 training rows; scaler fitting is training-only.\n"
        "LR sigmoid calibration is fitted only on 114 calibration rows; base model frozen.\n"
        "SVM reuses current build_models (training-only probability CV), not older saved SVM artifacts.\n"
        "Confidence=max(predict_proba); accept if confidence >= fixed threshold.\n"
        "Backups answer exactly the cases first-stage LR skips; combined coverage is 100%.\n"
        "Fractions below are proportions, not percentages. N/A means an empty subset.\n\n"
        "SEED 42: EVERY MODEL ANSWERS ALL 114 TEST CASES\n"
        + _format_table(full[full.seed == 42], ["model", "correct", "test_count", "accuracy"])
        + "\n\nSEEDS 42–46: FULL-COVERAGE ACCURACY (MEAN AND SAMPLE SD)\n"
        + _format_table(full_summary, ["model", "accuracy_mean", "accuracy_std"])
        + "\n\nSEED 42: FIXED-THRESHOLD ROUTING\n"
        + _format_table(fixed[fixed.seed == 42], [
            "variant", "threshold", "backup", "answered", "skipped", "first_coverage",
            "accepted_accuracy", "first_skipped_accuracy", "backup_skipped_accuracy", "combined_accuracy",
            "recovered_errors", "introduced_errors", "net_correct"])
        + "\n\nSEEDS 42–46: FIXED-THRESHOLD ROUTING MEANS\n"
        + _format_table(fixed_summary, [
            "variant", "threshold", "backup", "first_coverage_mean", "accepted_accuracy_mean",
            "first_skipped_accuracy_mean", "backup_skipped_accuracy_mean", "combined_accuracy_mean",
            "combined_accuracy_std", "delta_vs_first_mean", "delta_vs_backup_mean"])
        + "\n\nSEED 42: MATCHED COVERAGE (LABEL-FREE TOP-K, TIES BY ROW ID)\n"
        + _format_table(matched[matched.seed == 42], [
            "target_coverage", "variant", "backup", "answered", "first_coverage", "accepted_accuracy",
            "first_skipped_accuracy", "backup_skipped_accuracy", "combined_accuracy"])
        + "\n\nSEEDS 42–46: MATCHED-COVERAGE MEANS\n"
        + _format_table(matched_summary, [
            "target_coverage", "variant", "backup", "first_coverage_mean", "accepted_accuracy_mean",
            "first_skipped_accuracy_mean", "backup_skipped_accuracy_mean", "combined_accuracy_mean"])
        + "\n\nSEEDS 42–46: LR PROBABILITY METRICS\n"
        + _format_table(calibration, ["variant", "accuracy_mean", "log_loss_mean", "brier_score_mean",
                                      "ece_10_bins_mean"])
        + "\n\nInterpretation: evaluate gains against first-model and backup-only baselines.\n"
        "Recovered errors minus newly introduced errors equals the net change in correct answers.\n"
        "Calibration may change predicted labels and confidence ordering; it need not improve results.\n"
        "Matched coverage fixes k=floor(target_coverage * 114 + 0.5), then ranks confidence without labels.\n"
        "This is a comparison diagnostic, not a deployable threshold chosen on test data.\n"
        "Thresholds, target coverages, models, and seeds are fixed before evaluating these runs.\n"
        "Means/SDs describe five overlapping splits, not independent trials or confidence intervals.\n"
        "Subset means exclude empty subsets; summary *_count columns show contributing splits.\n"
        "Earlier seed-42 results were already inspected; this is not a new untouched final holdout.\n"
        "No operating threshold or best model is selected from these test results.\n"
    )


def run_breast_cancer_experiment(output_dir=DEFAULT_OUTPUT, seeds=SEEDS, make_plots=True):
    """Run fixed settings and persist predictions, routing, checks, tables, plots."""
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least one distinct seed")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    full, calibration, abstention, cascades, matched, routing, predictions, reliability = ([] for _ in range(8))
    X, y = load_dataset("breast_cancer")
    manifest = {
        "dataset": "Breast Cancer Wisconsin Diagnostic",
        "dataset_source": "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html",
        "rows": len(X), "features": X.shape[1], "class_labels": {"0": "malignant", "1": "benign"},
        "data_sha256": hashlib.sha256(pd.concat([X, y], axis=1).to_csv(index=True).encode()).hexdigest(),
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "joblib")},
        "seeds": list(seeds), "fixed_thresholds": list(THRESHOLDS),
        "matched_target_coverages": list(MATCHED_COVERAGES),
        "matched_rule": "k=floor(coverage*n+0.5); confidence descending, sample_index ascending; no labels",
        "calibration": "sigmoid CalibratedClassifierCV(FrozenEstimator(fitted_lr)); calibration rows only",
        "backup_training": "all training rows, never skipped test/calibration rows",
        "svm": "existing build_models SVM; 5-fold sigmoid probability CV entirely within training",
        "selection": "no model, threshold, hyperparameter, or method selection on test results",
        "limitations": "five overlapping splits; seed-42 test previously inspected; exploratory results",
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sorted((ROOT / "src").glob("*.py"))},
        "splits": [], "models": {},
    }
    checks = []
    for seed in seeds:
        train, cal, test, yt, yc, ye = load_data("breast_cancer", random_state=seed)
        parts = [set(part.index) for part in (train, cal, test)]
        assert not any(parts[i] & parts[j] for i, j in ((0, 1), (0, 2), (1, 2)))
        assert set.union(*parts) == set(X.index)
        assert (len(train), len(cal), len(test)) == (341, 114, 114)
        manifest["splits"].append({
            "seed": seed, "train_indices": train.index.tolist(),
            "calibration_indices": cal.index.tolist(), "test_indices": test.index.tolist(),
        })
        models = build_breast_cancer_models(seed)
        for name, model in models.items():
            manifest["models"][f"{seed}:{name}"] = repr(model)
            model.fit(train, yt)
        lr = models["logistic_regression"]
        before = lr.predict_proba(test)
        scaler = lr[0]
        assert scaler.n_samples_seen_ == len(train)
        np.testing.assert_allclose(scaler.mean_, train.mean())
        calibrated = calibrate_model(lr, cal, yc)
        np.testing.assert_array_equal(before, lr.predict_proba(test))
        models["logistic_regression_calibrated"] = calibrated
        labels = np.asarray(ye)
        frame = pd.DataFrame({"seed": seed, "sample_index": test.index, "y_true": labels})
        model_predictions, model_probabilities = {}, {}
        for name, model in models.items():
            probabilities = model.predict_proba(test)
            predicted = model.classes_[probabilities.argmax(axis=1)]
            # All reused models currently predict the maximum-probability class.
            np.testing.assert_array_equal(predicted, model.predict(test))
            model_predictions[name] = predicted
            model_probabilities[name] = probabilities
            frame[f"{name}_prediction"] = predicted
            frame[f"{name}_confidence"] = probabilities.max(axis=1)
            for column, label in enumerate(model.classes_):
                frame[f"{name}_probability_{label}"] = probabilities[:, column]
            full.append({"seed": seed, "model": name, "test_count": len(test),
                         "correct": int((predicted == labels).sum()), "accuracy": float((predicted == labels).mean())})
        predictions.append(frame)
        # Verify the original seed-42 demo without fitting or selecting settings.
        if seed == 42:
            assert int((model_predictions["logistic_regression"] == labels).sum()) == 112
            expected_answered = [114, 110, 107, 103, 94, 86, 72]
            actual = [int((before.max(axis=1) >= t).sum()) for t in THRESHOLDS]
            assert actual == expected_answered
            accepted_correct = [int(((before.max(axis=1) >= t)
                                     & (model_predictions["logistic_regression"] == labels)).sum())
                                for t in THRESHOLDS]
            assert accepted_correct == [112, 108, 106, 102, 94, 86, 72]
        for variant, name in (("raw", "logistic_regression"), ("calibrated", "logistic_regression_calibrated")):
            probability = model_probabilities[name]
            first = model_predictions[name]
            confidence = probability.max(axis=1)
            calibration.append({"seed": seed, "variant": variant,
                                **probability_metrics(labels, probability, lr.classes_)})
            for row in reliability_bins(labels, probability, lr.classes_):
                reliability.append({"seed": seed, "variant": variant, **row})
            policies = [("threshold", threshold, confidence >= threshold) for threshold in THRESHOLDS]
            for target in MATCHED_COVERAGES:
                count = int(np.floor(target * len(test) + 0.5))
                policies.append(("matched", target, matched_coverage_mask(confidence, test.index, count)))
            for policy, setting, accepted in policies:
                route = pd.DataFrame({"seed": seed, "variant": variant, "policy": policy,
                                      "setting": setting, "sample_index": test.index, "accepted": accepted})
                routing.append(route)
                if policy == "threshold":
                    result = summarize_abstention(labels, first, probability, setting)
                    abstention.append({"seed": seed, "variant": variant, "threshold": setting, **result})
                for backup in BACKUPS:
                    result = summarize_cascade(labels, first, model_predictions[backup], accepted)
                    combined = np.where(accepted, first, model_predictions[backup])
                    assert int((combined == labels).sum()) == result["combined_correct"]
                    assert result["net_correct"] == result["combined_correct"] - int((first == labels).sum())
                    row = {"seed": seed, "variant": variant, "backup": backup, **result}
                    if policy == "threshold":
                        cascades.append({**row, "threshold": setting})
                    else:
                        matched.append({**row, "target_coverage": setting})
        checks.append({"seed": seed, "split_disjoint_complete": True,
                       "train_only_scaler": True, "calibration_base_unchanged": True,
                       "model_predict_equals_argmax": True, "cascade_accounting": True,
                       "seed42_baseline_verified": True if seed == 42 else None,
                       "train_count": len(train), "calibration_count": len(cal), "test_count": len(test)})

    frames = {"full_coverage": pd.DataFrame(full), "calibration_metrics": pd.DataFrame(calibration),
              "abstention": pd.DataFrame(abstention), "cascade_thresholds": pd.DataFrame(cascades),
              "matched_coverage": pd.DataFrame(matched), "reliability": pd.DataFrame(reliability),
              "test_predictions": pd.concat(predictions, ignore_index=True),
              "routing": pd.concat(routing, ignore_index=True)}
    frames["full_coverage_summary"] = aggregate(frames["full_coverage"], ["model"], ["accuracy"])
    frames["calibration_metrics_summary"] = aggregate(frames["calibration_metrics"], ["variant"],
        ["accuracy", "balanced_accuracy", "log_loss", "brier_score", "ece_10_bins"])
    cascade_metrics = list(summarize_cascade([0], [0], [0], [True]))
    for source, keys in (("cascade_thresholds", ["variant", "threshold", "backup"]),
                         ("matched_coverage", ["variant", "target_coverage", "backup"])):
        frames[source + "_summary"] = aggregate(frames[source], keys, cascade_metrics)
    # Per-setting comparisons retain ties and losses instead of selecting winners.
    outcome_rows = []
    for key, group in frames["cascade_thresholds"].groupby(["variant", "threshold", "backup"], sort=False):
        outcome_rows.append({
            "variant": key[0], "threshold": key[1], "backup": key[2],
            "better_than_first": int((group.net_correct > 0).sum()),
            "ties_first": int((group.net_correct == 0).sum()),
            "worse_than_first": int((group.net_correct < 0).sum()),
            "better_than_backup": int((group.delta_vs_backup > 1e-12).sum()),
            "ties_backup": int((group.delta_vs_backup.abs() <= 1e-12).sum()),
            "worse_than_backup": int((group.delta_vs_backup < -1e-12).sum()),
        })
    frames["cascade_outcomes"] = pd.DataFrame(outcome_rows)
    raw = frames["matched_coverage"].query("variant == 'raw'")
    cal = frames["matched_coverage"].query("variant == 'calibrated'")
    pairs = raw.merge(cal, on=["seed", "target_coverage", "backup"], suffixes=("_raw", "_calibrated"),
                      validate="one_to_one")
    comparison = pairs[["seed", "target_coverage", "backup"]].copy()
    for metric in ("answered", "first_coverage", "accepted_accuracy", "combined_accuracy"):
        comparison[f"{metric}_raw"] = pairs[f"{metric}_raw"]
        comparison[f"{metric}_calibrated"] = pairs[f"{metric}_calibrated"]
        comparison[f"{metric}_delta"] = pairs[f"{metric}_calibrated"] - pairs[f"{metric}_raw"]
    assert (comparison.answered_delta == 0).all()
    frames["matched_calibration_comparison"] = comparison
    for name, frame in frames.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    if make_plots:
        from .plots import plot_breast_cancer_results
        plot_breast_cancer_results(frames, output)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    (output / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    summary = _summary_text(frames)
    (output / "summary.txt").write_text(summary)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    run_breast_cancer_experiment(args.output_dir, make_plots=not args.no_plots)
    print((args.output_dir / "summary.txt").read_text())


if __name__ == "__main__":
    main()
