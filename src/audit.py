"""Verify saved experiment tables independently from row-level predictions."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cascade import matched_coverage_mask, summarize_cascade
from .data import DATA_DIR, load_data, load_dataset
from .evaluation import aggregate, probability_metrics, reliability_bins


VARIANTS = {"raw": "logistic_regression", "calibrated": "logistic_regression_calibrated"}
BACKUPS = ("gradient_boosting", "random_forest")


def check_table(actual, expected, keys):
    """Reject missing/duplicate keys, changed values, or zero-filled N/A values."""
    assert not actual.duplicated(keys).any(), f"Duplicate keys: {keys}"
    assert not expected.duplicated(keys).any()
    actual = actual.set_index(keys).sort_index()
    expected = expected.set_index(keys).sort_index()
    pd.testing.assert_index_equal(actual.index, expected.index, exact=False)
    for column in expected:
        assert column in actual, f"Missing column {column}"
        if pd.api.types.is_numeric_dtype(expected[column]):
            np.testing.assert_allclose(actual[column], expected[column], rtol=1e-10, atol=1e-12, equal_nan=True,
                                       err_msg=f"Incorrect {column}")
        else:
            pd.testing.assert_series_equal(actual[column], expected[column], check_dtype=False)


def audit_dataset(output_dir, write_report=True):
    """Check hashes, exact splits, preprocessing records, and all saved metrics.

    Saved predictions share a case-ID column across models. Routing is joined
    by ID rather than trusted by row position. Fit behavior is additionally
    verified by the regression tests and the runner's frozen-base checks.
    Returns verified tables and a machine-readable report; failures raise.
    """
    output = Path(output_dir)
    manifest = json.loads((output / "manifest.json").read_text())
    settings = json.loads((output / "settings.json").read_text())
    checks = json.loads((output / "checks.json").read_text())
    dataset = manifest["dataset_id"]
    source_dir = Path(__file__).resolve().parent
    assert set(manifest["source_sha256"]) == {path.name for path in source_dir.glob("*.py")}
    for name, digest in manifest["source_sha256"].items():
        assert hashlib.sha256((source_dir / name).read_bytes()).hexdigest() == digest, name
    raw_path = DATA_DIR / manifest["dataset_metadata"]["filename"]
    assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == manifest["raw_file_sha256"]
    X, y = load_dataset(dataset)
    assert hashlib.sha256(pd.concat([X, y], axis=1).to_csv(index=True).encode()).hexdigest() == manifest["data_sha256"]
    for key, value in settings.items():
        if key != "parameter_encoding":
            assert manifest[key] == value, f"Settings differ from manifest: {key}"
    seeds = manifest["seeds"]
    assert len(seeds) == len(set(seeds))
    splits = {part["seed"]: part for part in manifest["splits"]}
    assert len(splits) == len(seeds) == len(checks)
    assert {part["seed"] for part in checks} == set(seeds)
    runtime_checks = {part["seed"]: part for part in checks}
    thresholds = manifest["fixed_thresholds"]
    coverages = manifest["matched_target_coverages"]
    table_names = (
        "full_coverage", "calibration_metrics", "abstention", "cascade_thresholds", "matched_coverage",
        "reliability", "test_predictions", "routing", "full_coverage_summary", "calibration_metrics_summary",
        "cascade_thresholds_summary", "matched_coverage_summary", "cascade_outcomes", "matched_calibration_comparison",
    )
    tables = {name: pd.read_csv(output / f"{name}.csv") for name in table_names}
    predictions, routing = tables["test_predictions"], tables["routing"]
    assert set(predictions.seed) == set(seeds)
    assert not predictions.duplicated(["seed", "sample_index"]).any()
    assert pd.api.types.is_bool_dtype(routing.accepted), "Routing flags must be boolean"
    assert not routing.duplicated(["seed", "variant", "policy", "setting", "sample_index"]).any()
    route_groups = routing.groupby(["seed", "variant", "policy", "setting"], sort=False)
    rows = {name: [] for name in ("full_coverage", "calibration_metrics", "abstention", "cascade_thresholds",
                                  "matched_coverage", "reliability", "routing")}
    models = ("logistic_regression", "random_forest", "svm", "gradient_boosting", "logistic_regression_calibrated")
    classes = np.array(sorted(y.unique()))
    for seed in seeds:
        train, cal, test, _, _, ye = load_data(dataset, seed)
        split = splits[seed]
        for key, part in (("train_indices", train), ("calibration_indices", cal), ("test_indices", test)):
            assert split[key] == part.index.tolist(), f"Changed {key}, seed {seed}"
        parts = [set(part.index) for part in (train, cal, test)]
        assert not any(parts[i] & parts[j] for i, j in ((0, 1), (0, 2), (1, 2)))
        assert set.union(*parts) == set(X.index)
        recorded = runtime_checks[seed]
        assert (recorded["train_count"], recorded["calibration_count"], recorded["test_count"]) == tuple(map(len, (train, cal, test)))
        for flag in ("split_disjoint_complete", "train_only_scaler", "calibration_base_unchanged", "cascade_accounting"):
            assert recorded[flag] is True, flag
        for model in models[:-1]:
            preprocessing = recorded["preprocessing"][model]
            assert preprocessing["training_rows"] == len(train)
            values = train
            if dataset == "pima":
                assert recorded["train_only_imputation"] is True
                np.testing.assert_allclose(preprocessing["imputation_medians"], train.median())
                values = train.fillna(train.median())
            if model in ("logistic_regression", "svm"):
                assert preprocessing["scaler_samples"] == len(train)
                np.testing.assert_allclose(preprocessing["scaler_mean"], np.asarray(values).mean(axis=0))
        cases = predictions[predictions.seed == seed].set_index("sample_index")
        assert set(cases.index) == set(test.index), "Models do not use the expected test case IDs"
        cases = cases.loc[test.index]
        np.testing.assert_array_equal(cases.y_true, ye)
        labels = cases.y_true.to_numpy()
        for model in models:
            probabilities = cases[[f"{model}_probability_{label}" for label in classes]].to_numpy()
            assert np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()
            np.testing.assert_allclose(probabilities.sum(axis=1), 1)
            predicted = classes[probabilities.argmax(axis=1)]
            np.testing.assert_array_equal(cases[f"{model}_prediction"], predicted)
            np.testing.assert_allclose(cases[f"{model}_confidence"], probabilities.max(axis=1))
            correct = int((predicted == labels).sum())
            rows["full_coverage"].append({"seed": seed, "model": model, "test_count": len(test),
                                          "correct": correct, "accuracy": correct / len(test)})
        for variant, model in VARIANTS.items():
            probabilities = cases[[f"{model}_probability_{label}" for label in classes]].to_numpy()
            first = cases[f"{model}_prediction"].to_numpy()
            confidence = probabilities.max(axis=1)
            rows["calibration_metrics"].append({"seed": seed, "variant": variant,
                                                 **probability_metrics(labels, probabilities, classes)})
            rows["reliability"].extend({"seed": seed, "variant": variant, **row}
                                        for row in reliability_bins(labels, probabilities, classes))
            policies = [("threshold", t, confidence >= t) for t in thresholds]
            policies += [("matched", target, matched_coverage_mask(confidence, cases.index,
                          int(np.floor(target * len(test) + 0.5)))) for target in coverages]
            for policy, setting, accepted in policies:
                actual_route = route_groups.get_group((seed, variant, policy, setting)).set_index("sample_index")
                assert set(actual_route.index) == set(cases.index), "Routing case IDs differ from model case IDs"
                np.testing.assert_array_equal(actual_route.loc[cases.index].accepted, accepted)
                rows["routing"].extend({"seed": seed, "variant": variant, "policy": policy, "setting": setting,
                                         "sample_index": int(index), "accepted": bool(answer)}
                                        for index, answer in zip(cases.index, accepted))
                answered = int(accepted.sum())
                accepted_correct = int((accepted & (first == labels)).sum())
                if policy == "threshold":
                    rows["abstention"].append({"seed": seed, "variant": variant, "threshold": setting,
                        "answered": answered, "skipped": len(test) - answered, "coverage": answered / len(test),
                        "accuracy": accepted_correct / answered if answered else None})
                for backup in BACKUPS:
                    backup_pred = cases[f"{backup}_prediction"].to_numpy()
                    values = summarize_cascade(labels, first, backup_pred, accepted)
                    # Independent count identities catch compensating errors in percentages.
                    backup_correct = int((~accepted & (backup_pred == labels)).sum())
                    combined_correct = int((np.where(accepted, first, backup_pred) == labels).sum())
                    assert values["accepted_correct"] == accepted_correct
                    assert values["backup_skipped_correct"] == backup_correct
                    assert combined_correct == accepted_correct + backup_correct == values["combined_correct"]
                    recovered = int((~accepted & (first != labels) & (backup_pred == labels)).sum())
                    introduced = int((~accepted & (first == labels) & (backup_pred != labels)).sum())
                    assert recovered == values["recovered_errors"] and introduced == values["introduced_errors"]
                    assert combined_correct - int((first == labels).sum()) == recovered - introduced == values["net_correct"]
                    key = "threshold" if policy == "threshold" else "target_coverage"
                    name = "cascade_thresholds" if policy == "threshold" else "matched_coverage"
                    rows[name].append({"seed": seed, "variant": variant, "backup": backup, key: setting, **values})
    expected = {name: pd.DataFrame(values) for name, values in rows.items()}
    keys = {
        "full_coverage": ["seed", "model"], "calibration_metrics": ["seed", "variant"],
        "abstention": ["seed", "variant", "threshold"], "reliability": ["seed", "variant", "bin"],
        "cascade_thresholds": ["seed", "variant", "threshold", "backup"],
        "matched_coverage": ["seed", "variant", "target_coverage", "backup"],
        "routing": ["seed", "variant", "policy", "setting", "sample_index"],
    }
    for name in expected:
        check_table(tables[name], expected[name], keys[name])
    summaries = {
        "full_coverage": (["model"], ["accuracy"]),
        "calibration_metrics": (["variant"], ["accuracy", "balanced_accuracy", "log_loss", "brier_score", "ece_10_bins"]),
        "cascade_thresholds": (["variant", "threshold", "backup"], list(summarize_cascade([0], [0], [0], [True]))),
        "matched_coverage": (["variant", "target_coverage", "backup"], list(summarize_cascade([0], [0], [0], [True]))),
    }
    for name, (group_keys, metrics) in summaries.items():
        check_table(tables[name + "_summary"], aggregate(expected[name], group_keys, metrics), group_keys)
    pairs = tables["matched_calibration_comparison"]
    pair_keys = ["seed", "target_coverage", "backup"]
    raw = expected["matched_coverage"].query("variant == 'raw'")
    calibrated = expected["matched_coverage"].query("variant == 'calibrated'")
    joined = raw.merge(calibrated, on=pair_keys, suffixes=("_raw", "_calibrated"), validate="one_to_one")
    expected_pairs = joined[pair_keys].copy()
    for metric in ("answered", "first_coverage", "accepted_accuracy", "combined_accuracy"):
        expected_pairs[f"{metric}_raw"] = joined[f"{metric}_raw"]
        expected_pairs[f"{metric}_calibrated"] = joined[f"{metric}_calibrated"]
        expected_pairs[f"{metric}_delta"] = joined[f"{metric}_calibrated"] - joined[f"{metric}_raw"]
    assert (expected_pairs.answered_delta == 0).all()
    check_table(pairs, expected_pairs, pair_keys)
    outcome_rows = []
    for identity, group in expected["cascade_thresholds"].groupby(["variant", "threshold", "backup"], sort=False):
        outcome_rows.append({"variant": identity[0], "threshold": identity[1], "backup": identity[2],
            "better_than_first": int((group.net_correct > 0).sum()), "ties_first": int((group.net_correct == 0).sum()),
            "worse_than_first": int((group.net_correct < 0).sum()),
            "better_than_backup": int((group.delta_vs_backup > 1e-12).sum()),
            "ties_backup": int((group.delta_vs_backup.abs() <= 1e-12).sum()),
            "worse_than_backup": int((group.delta_vs_backup < -1e-12).sum())})
    check_table(tables["cascade_outcomes"], pd.DataFrame(outcome_rows), ["variant", "threshold", "backup"])
    report = {"dataset": dataset, "passed": True, "seeds": seeds, "prediction_rows": len(predictions),
              "standalone_rows": len(tables["full_coverage"]), "selective_rows": len(tables["abstention"]),
              "cascade_rows": len(tables["cascade_thresholds"]), "matched_rows": len(tables["matched_coverage"]),
              "checks": ["source and data hashes", "split disjointness and exact row IDs", "training preprocessing statistics",
                         "frozen-calibration runtime checks", "probability/label/confidence alignment", "threshold >= boundary",
                         "matched answered counts", "empty-subset N/A", "accepted correct + routed backup correct",
                         "recovered and introduced errors", "aggregate means, sample SDs, and counts", "paired matched comparisons"],
              "input_sha256": {name + ".csv": hashlib.sha256((output / f"{name}.csv").read_bytes()).hexdigest()
                               for name in table_names}}
    if write_report:
        (output / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        (output / "audit.txt").write_text(f"{dataset}: saved-output audit passed across {len(seeds)} seeds.\n"
            f"Verified {report['standalone_rows']} standalone, {report['selective_rows']} selective, "
            f"{report['cascade_rows']} cascade, and {report['matched_rows']} matched rows.\n"
            + "\n".join(report["checks"]) + "\nSee audit.json for input hashes and counts.\n")
    return tables, report
