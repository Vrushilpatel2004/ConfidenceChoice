"""Build dataset-separated final comparison CSVs from audited seed results."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from .audit import audit_dataset, check_table
from .data import DATASETS
from .evaluation import aggregate


def summarize(frame, keys, metrics, nullable=()):
    """Summarize within datasets; undefined accuracies have explicit counts."""
    result = aggregate(frame, keys, metrics)
    columns = [*keys, *(f"{metric}_{stat}" for metric in metrics for stat in ("mean", "std")),
               *(f"{metric}_count" for metric in nullable)]
    counts = frame.groupby(keys, sort=False).seed.nunique().rename("seed_count").reset_index()
    return result[columns].merge(counts, on=keys, validate="one_to_one")


def paired_outcomes(frame, keys, metric, prefix=""):
    """Use a numerical tolerance only to classify ties, never to hide deltas."""
    rows = []
    for identity, group in frame.groupby(keys, sort=False):
        values = group[metric].dropna()
        rows.append({**dict(zip(keys, identity)),
                     prefix + "wins": int((values > 1e-12).sum()),
                     prefix + "ties": int((values.abs() <= 1e-12).sum()),
                     prefix + "losses": int((values < -1e-12).sum())})
    return pd.DataFrame(rows)


def comparison_tables(frames):
    """All differences are paired by dataset and seed before aggregation."""
    full = frames["full_coverage"]
    selective = frames["abstention"].rename(columns={"coverage": "first_coverage", "accuracy": "selective_accuracy"})
    fixed = frames["cascade_thresholds"]
    outputs = {
        "standalone_accuracy": summarize(full, ["dataset", "model"], ["accuracy"]),
        "selective_accuracy": summarize(selective, ["dataset", "variant", "threshold"],
            ["answered", "skipped", "first_coverage", "selective_accuracy"], nullable=["selective_accuracy"]),
        "combined_accuracy": summarize(fixed, ["dataset", "variant", "threshold", "backup"],
            ["combined_accuracy", "recovered_errors", "introduced_errors", "net_correct"]),
        "calibration_metrics": summarize(frames["calibration_metrics"], ["dataset", "variant"],
            ["accuracy", "brier_score", "log_loss", "ece_10_bins"]),
        "matched_coverage": summarize(frames["matched_coverage"], ["dataset", "variant", "target_coverage", "backup"],
            ["answered", "first_coverage", "accepted_accuracy", "combined_accuracy"], nullable=["accepted_accuracy"]),
    }
    baselines = full.rename(columns={"model": "standalone_model", "correct": "standalone_correct"})
    differences = fixed.merge(baselines[["dataset", "seed", "standalone_model", "standalone_correct", "test_count"]],
                              on=["dataset", "seed"], validate="many_to_many")
    differences["delta_accuracy"] = (differences.combined_correct - differences.standalone_correct) / differences.test_count
    keys = ["dataset", "variant", "threshold", "backup", "standalone_model"]
    outputs["standalone_differences"] = summarize(differences, keys, ["delta_accuracy"]).merge(
        paired_outcomes(differences, keys, "delta_accuracy"), on=keys, validate="one_to_one")
    pairs = frames["matched_calibration_comparison"].copy()
    assert (pairs.answered_delta == 0).all() and (pairs.first_coverage_delta == 0).all()
    pair_keys = ["dataset", "seed", "target_coverage", "backup"]
    pair_metrics = ["answered_raw", "answered_calibrated", "first_coverage_raw", "first_coverage_calibrated",
                    "accepted_accuracy_raw", "accepted_accuracy_calibrated", "accepted_accuracy_delta",
                    "combined_accuracy_raw", "combined_accuracy_calibrated", "combined_accuracy_delta"]
    outputs["matched_pairs"] = pairs[[*pair_keys, *pair_metrics]]
    keys = ["dataset", "target_coverage", "backup"]
    outputs["matched_paired_summary"] = summarize(pairs, keys,
        ["first_coverage_raw", "accepted_accuracy_raw", "accepted_accuracy_calibrated", "accepted_accuracy_delta",
         "combined_accuracy_raw", "combined_accuracy_calibrated", "combined_accuracy_delta"],
        nullable=["accepted_accuracy_delta"])
    for metric, prefix in (("accepted_accuracy_delta", "selective_"), ("combined_accuracy_delta", "combined_")):
        outputs["matched_paired_summary"] = outputs["matched_paired_summary"].merge(
            paired_outcomes(pairs, keys, metric, prefix), on=keys, validate="one_to_one")
    return outputs


def build_comparison(results_root, datasets=DATASETS):
    """Audit every selected dataset, then write concise CSVs and provenance."""
    root = Path(results_root)
    if not datasets or len(set(datasets)) != len(datasets):
        raise ValueError("Choose distinct datasets")
    collected = {name: [] for name in ("full_coverage", "abstention", "cascade_thresholds",
                                      "calibration_metrics", "matched_coverage", "matched_calibration_comparison")}
    reports, inputs = [], {}
    for dataset in datasets:
        tables, report = audit_dataset(root / dataset)
        assert report["dataset"] == dataset
        reports.append(report)
        for name in collected:
            collected[name].append(tables[name].assign(dataset=dataset))
        manifest_path = root / dataset / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        inputs[dataset] = {"manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                          "tables_sha256": report["input_sha256"], "seeds": report["seeds"],
                          "class_labels": manifest["class_labels"], "rows": manifest["rows"],
                          "duplicate_feature_target_rows": manifest["duplicate_feature_target_rows"]}
    frames = {name: pd.concat(parts, ignore_index=True) for name, parts in collected.items()}
    outputs = comparison_tables(frames)
    directory = root / "comparison"
    directory.mkdir(parents=True, exist_ok=True)
    keys = {
        "standalone_accuracy": ["dataset", "model"], "selective_accuracy": ["dataset", "variant", "threshold"],
        "combined_accuracy": ["dataset", "variant", "threshold", "backup"],
        "calibration_metrics": ["dataset", "variant"],
        "standalone_differences": ["dataset", "variant", "threshold", "backup", "standalone_model"],
        "matched_coverage": ["dataset", "variant", "target_coverage", "backup"],
        "matched_pairs": ["dataset", "seed", "target_coverage", "backup"],
        "matched_paired_summary": ["dataset", "target_coverage", "backup"],
    }
    for name, frame in outputs.items():
        path = directory / f"{name}.csv"
        frame.to_csv(path, index=False)
        check_table(pd.read_csv(path), frame, keys[name])
    metadata = {
        "datasets": list(datasets), "dataset_pooling": "none; every grouping includes dataset",
        "units": "accuracy, coverage, Brier, log loss, ECE and differences are unscaled numeric values; accuracy/coverage use proportions",
        "standard_deviation": "sample SD across seeds, ddof=1; not an independent-trial confidence interval",
        "undefined_accuracy": "blank/NaN, never zero; *_count records nonempty seeds, seed_count records all seeds",
        "difference_direction": "standalone_differences: combined minus standalone; matched pairs: calibrated minus raw",
        "paired_statistics": "subtract within the same dataset/seed/setting, then compute mean and SD of those differences",
        "tie_tolerance": 1e-12, "threshold_selection": "none; all fixed settings retained, including ties and losses",
        "ece": "top-label ECE in ten equal-width bins", "brier": "half the multiclass squared-error sum; ordinary binary Brier here",
        "inputs": inputs, "output_rows": {name: len(frame) for name, frame in outputs.items()},
        "verification": "input tables verified against case-level predictions and routing before aggregation; CSV read-back verified",
    }
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    (directory / "audit.json").write_text(json.dumps({"passed": True, "datasets": reports}, indent=2) + "\n")
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent.parent / "results")
    args = parser.parse_args()
    outputs = build_comparison(args.results_dir)
    print(f"Audited all datasets; wrote {len(outputs)} comparison CSVs to {args.results_dir / 'comparison'}")


if __name__ == "__main__":
    main()
