"""Run all fixed dataset experiments: python -m src.experiment."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from .abstention import summarize_abstention
from .baseline import build_models
from .calibration import calibrate_model
from .cascade import matched_coverage_mask, summarize_cascade
from .data import DATASETS, DATASET_INFO, DATA_DIR, PIMA_ZERO_MISSING, load_data, load_dataset
from .evaluation import aggregate, probability_metrics, reliability_bins


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "results"
SEEDS = (42, 43, 44, 45, 46)
THRESHOLDS = (0.0, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99)
MATCHED_COVERAGES = (0.60, 0.70, 0.80, 0.90, 0.95, 1.00)
BACKUPS = ("gradient_boosting", "random_forest")


def build_experiment_models(seed, dataset="breast_cancer"):
    """Identical fixed estimators; Pima adds training-fitted median imputation."""
    impute = dataset == "pima"
    models = build_models(random_state=seed, impute_missing=impute)
    boosting = GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=3, random_state=seed
    )
    models["gradient_boosting"] = (make_pipeline(SimpleImputer(strategy="median"), boosting)
                                   if impute else boosting)
    return models


def check_training_preprocessing(model, train):
    """Check full-training statistics, including the SVM's final pipeline."""
    pipeline = model.calibrated_classifiers_[0].estimator if hasattr(model, "calibrated_classifiers_") else model
    steps = getattr(pipeline, "named_steps", {})
    values = train
    report = {"training_rows": len(train)}
    if "simpleimputer" in steps:
        imputer = steps["simpleimputer"]
        np.testing.assert_allclose(imputer.statistics_, train.median().to_numpy())
        report["imputation_medians"] = imputer.statistics_.tolist()
        values = imputer.transform(train)
    if "standardscaler" in steps:
        scaler = steps["standardscaler"]
        assert scaler.n_samples_seen_ == len(train)
        np.testing.assert_allclose(scaler.mean_, np.asarray(values).mean(axis=0))
        report["scaler_mean"] = scaler.mean_.tolist()
        report["scaler_samples"] = int(scaler.n_samples_seen_)
    return report


def setting_value(value):
    """Keep JSON strict; imputer missing_values=NaN is represented as 'nan'."""
    if isinstance(value, float) and not np.isfinite(value):
        return repr(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _format_table(frame, columns):
    return frame[columns].to_string(index=False, na_rep="N/A", float_format=lambda x: f"{x:.4f}")


def _summary_text(frames, info, seeds, split_sizes, duplicate_rows):
    train_count, cal_count, test_count = split_sizes
    first_seed = seeds[0]
    seed_text = ", ".join(map(str, seeds))
    full, full_summary = frames["full_coverage"], frames["full_coverage_summary"]
    fixed, fixed_summary = frames["cascade_thresholds"], frames["cascade_thresholds_summary"]
    matched = frames["matched_coverage"]
    calibration = frames["calibration_metrics_summary"]
    matched_summary = aggregate(matched, ["target_coverage", "variant", "backup"],
                                ["first_coverage", "accepted_accuracy", "first_skipped_accuracy",
                                 "backup_skipped_accuracy", "combined_accuracy"])
    return (
        f"ConfidenceChoice | {info['name']}\n"
        f"Source: {info['source_url']}\n"
        f"Class meanings: {info['class_labels']}\n"
        f"Exact duplicate feature/target rows: {duplicate_rows}; original row-based splitting retained.\n"
        f"Protocol: stratified {train_count}/{cal_count}/{test_count} train/calibration/test; seeds {seed_text}.\n"
        f"Every base model is fitted on all {train_count} training rows; imputation/scaling are training-only.\n"
        f"LR sigmoid calibration is fitted only on {cal_count} calibration rows; base model frozen.\n"
        "SVM reuses current build_models (training-only probability CV), not older saved SVM artifacts.\n"
        "Confidence=max(predict_proba); accept if confidence >= fixed threshold.\n"
        "Backups answer exactly the cases first-stage LR skips; combined coverage is 100%.\n"
        "Fractions below are proportions, not percentages. N/A means an empty subset.\n\n"
        f"SEED {first_seed}: EVERY MODEL ANSWERS ALL {test_count} TEST CASES\n"
        + _format_table(full[full.seed == first_seed], ["model", "correct", "test_count", "accuracy"])
        + f"\n\nSEEDS {seed_text}: FULL-COVERAGE ACCURACY (MEAN AND SAMPLE SD)\n"
        + _format_table(full_summary, ["model", "accuracy_mean", "accuracy_std"])
        + f"\n\nSEED {first_seed}: FIXED-THRESHOLD ROUTING\n"
        + _format_table(fixed[fixed.seed == first_seed], [
            "variant", "threshold", "backup", "answered", "skipped", "first_coverage",
            "accepted_accuracy", "first_skipped_accuracy", "backup_skipped_accuracy", "combined_accuracy",
            "recovered_errors", "introduced_errors", "net_correct"])
        + f"\n\nSEEDS {seed_text}: FIXED-THRESHOLD ROUTING MEANS\n"
        + _format_table(fixed_summary, [
            "variant", "threshold", "backup", "first_coverage_mean", "accepted_accuracy_mean",
            "first_skipped_accuracy_mean", "backup_skipped_accuracy_mean", "combined_accuracy_mean",
            "combined_accuracy_std", "delta_vs_first_mean", "delta_vs_backup_mean"])
        + f"\n\nSEED {first_seed}: MATCHED COVERAGE (LABEL-FREE TOP-K, TIES BY ROW ID)\n"
        + _format_table(matched[matched.seed == first_seed], [
            "target_coverage", "variant", "backup", "answered", "first_coverage", "accepted_accuracy",
            "first_skipped_accuracy", "backup_skipped_accuracy", "combined_accuracy"])
        + f"\n\nSEEDS {seed_text}: MATCHED-COVERAGE MEANS\n"
        + _format_table(matched_summary, [
            "target_coverage", "variant", "backup", "first_coverage_mean", "accepted_accuracy_mean",
            "first_skipped_accuracy_mean", "backup_skipped_accuracy_mean", "combined_accuracy_mean"])
        + f"\n\nSEEDS {seed_text}: LR PROBABILITY METRICS\n"
        + _format_table(calibration, ["variant", "accuracy_mean", "log_loss_mean", "brier_score_mean",
                                      "ece_10_bins_mean"])
        + "\n\nInterpretation: evaluate gains against first-model and backup-only baselines.\n"
        "Recovered errors minus newly introduced errors equals the net change in correct answers.\n"
        "Calibration may change predicted labels and confidence ordering; it need not improve results.\n"
        f"Matched coverage fixes k=floor(target_coverage * {test_count} + 0.5), then ranks confidence without labels.\n"
        "This is a comparison diagnostic, not a deployable threshold chosen on test data.\n"
        "Thresholds, target coverages, models, and seeds are fixed before evaluating these runs.\n"
        f"Means/SDs describe {len(seeds)} overlapping splits, not independent trials or confidence intervals.\n"
        "Subset means exclude empty subsets; summary *_count columns show contributing splits.\n"
        "The Breast Cancer seed-42 test was previously inspected; these are exploratory comparisons.\n"
        "No operating threshold or best model is selected from these test results.\n"
    )


def run_dataset_experiment(dataset="breast_cancer", output_dir=None, seeds=SEEDS, make_plots=True,
                           model_factory=None, calibration_fit=None):
    """Run fixed settings and persist predictions, routing, checks, tables, plots."""
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least one distinct seed")
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}; choose from {DATASETS}")
    info = DATASET_INFO[dataset]
    output = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT / dataset
    output.mkdir(parents=True, exist_ok=True)
    full, calibration, abstention, cascades, matched, routing, predictions, reliability = ([] for _ in range(8))
    X, y = load_dataset(dataset)
    manifest = {
        "dataset": info["name"], "dataset_id": dataset, "dataset_metadata": info,
        "dataset_source": info["source_url"],
        "raw_file_sha256": hashlib.sha256((DATA_DIR / info["filename"]).read_bytes()).hexdigest(),
        "feature_names": X.columns.tolist(),
        "class_counts": {str(label): int(count) for label, count in y.value_counts().sort_index().items()},
        "missing_counts": {name: int(count) for name, count in X.isna().sum().items()},
        "preprocessing": ("Pima: specified zero measurements become NaN; median imputation inside all model pipelines; scaling inside LR/SVM pipelines including SVM CV; zero pregnancies valid"
                          if dataset == "pima" else "Original LR/SVM scaling only; no imputation needed"),
        "zero_as_missing_columns": list(PIMA_ZERO_MISSING) if dataset == "pima" else [],
        "rows": len(X), "features": X.shape[1], "class_labels": info["class_labels"],
        "duplicate_feature_target_rows": int(pd.concat([X, y], axis=1).duplicated().sum()),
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
        "limitations": "five overlapping splits; Breast Cancer seed-42 test previously inspected; exploratory results; identical feature rows may occur across row-based splits",
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sorted((ROOT / "src").glob("*.py"))},
        "splits": [], "models": {}, "model_parameters": {},
    }
    checks = []
    for seed in seeds:
        train, cal, test, yt, yc, ye = load_data(dataset, random_state=seed)
        parts = [set(part.index) for part in (train, cal, test)]
        assert not any(parts[i] & parts[j] for i, j in ((0, 1), (0, 2), (1, 2)))
        assert set.union(*parts) == set(X.index)
        expected_test = int(np.ceil(len(X) * 0.20))
        expected_cal = int(np.ceil((len(X) - expected_test) * 0.25))
        assert (len(train), len(cal), len(test)) == (len(X) - expected_test - expected_cal, expected_cal, expected_test)
        for features, labels in ((train, yt), (cal, yc), (test, ye)):
            assert features.index.equals(labels.index)
            assert set(labels) == set(y)
        if dataset == "breast_cancer":
            assert (len(train), len(cal), len(test)) == (341, 114, 114)
        manifest["splits"].append({
            "seed": seed, "train_indices": train.index.tolist(),
            "calibration_indices": cal.index.tolist(), "test_indices": test.index.tolist(),
        })
        models = model_factory(seed) if model_factory else build_experiment_models(seed, dataset)
        preprocessing_checks = {}
        for name, model in models.items():
            manifest["models"][f"{seed}:{name}"] = repr(model)
            manifest["model_parameters"][f"{seed}:{name}"] = {
                key: setting_value(value)
                for key, value in model.get_params(deep=True).items()
            }
            model.fit(train, yt)
            preprocessing_checks[name] = check_training_preprocessing(model, train)
        lr = models["logistic_regression"]
        before = lr.predict_proba(test)
        calibrated = (calibration_fit or calibrate_model)(lr, cal, yc)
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
        if dataset == "breast_cancer" and seed == 42:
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
                    assert result["combined_correct"] == result["accepted_correct"] + result["backup_skipped_correct"]
                    assert result["net_correct"] == result["combined_correct"] - int((first == labels).sum())
                    row = {"seed": seed, "variant": variant, "backup": backup, **result}
                    if policy == "threshold":
                        cascades.append({**row, "threshold": setting})
                    else:
                        matched.append({**row, "target_coverage": setting})
        # Equal row IDs never overlap. Also report identical feature vectors
        # across splits without changing the requested row-based protocol.
        signatures = [set(pd.util.hash_pandas_object(part, index=False).tolist()) for part in (train, cal, test)]
        checks.append({"seed": seed, "split_disjoint_complete": True,
                       "train_only_scaler": True, "calibration_base_unchanged": True,
                       "train_only_imputation": True if dataset == "pima" else None,
                       "identical_feature_vectors_train_test": len(signatures[0] & signatures[2]),
                       "model_predict_equals_argmax": True, "cascade_accounting": True,
                       "seed42_baseline_verified": True if dataset == "breast_cancer" and seed == 42 else None,
                       "preprocessing": preprocessing_checks,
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
        from .plots import plot_experiment_results
        plot_experiment_results(frames, output, info["plot_title"], seeds)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    (output / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    settings = {key: manifest[key] for key in (
        "seeds", "fixed_thresholds", "matched_target_coverages", "matched_rule", "calibration",
        "backup_training", "svm", "selection", "preprocessing", "zero_as_missing_columns", "models", "model_parameters"
    )}
    settings["parameter_encoding"] = "Non-finite parameter values and estimator objects use repr strings; 'nan' is the imputer's missing_values setting."
    (output / "settings.json").write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n")
    summary = _summary_text(frames, info, seeds, (len(train), len(cal), len(test)),
                            manifest["duplicate_feature_target_rows"])
    (output / "summary.txt").write_text(summary)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Root containing one output folder per dataset")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if len(set(args.datasets)) != len(args.datasets):
        parser.error("datasets must be distinct")
    for dataset in args.datasets:
        print(f"Running {dataset}: fixed seeds {SEEDS}", flush=True)
        frames = run_dataset_experiment(dataset, args.output_dir / dataset, make_plots=not args.no_plots)
        print(frames["full_coverage_summary"][["model", "accuracy_mean", "accuracy_std"]].to_string(index=False), flush=True)
        print(frames["calibration_metrics_summary"][["variant", "log_loss_mean", "brier_score_mean"]].to_string(index=False), flush=True)
        print(f"Saved tables, predictions, routing, settings, checks, and plots: {args.output_dir / dataset}\n", flush=True)
    from .comparison import build_comparison
    build_comparison(args.output_dir, args.datasets)
    print(f"Audited saved predictions and wrote comparisons: {args.output_dir / 'comparison'}", flush=True)


if __name__ == "__main__":
    main()
