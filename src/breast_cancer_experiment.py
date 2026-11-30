"""Compatibility entry point for the original Breast Cancer-only experiment."""

import argparse
from pathlib import Path

from .calibration import calibrate_model
from .experiment import (
    BACKUPS, MATCHED_COVERAGES, SEEDS, THRESHOLDS, ROOT,
    build_experiment_models, run_dataset_experiment,
)

DEFAULT_OUTPUT = ROOT / "results" / "breast_cancer"


def build_breast_cancer_models(seed):
    return build_experiment_models(seed, "breast_cancer")


def run_breast_cancer_experiment(output_dir=DEFAULT_OUTPUT, seeds=SEEDS, make_plots=True):
    return run_dataset_experiment(
        "breast_cancer", output_dir, seeds, make_plots,
        model_factory=build_breast_cancer_models, calibration_fit=calibrate_model,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    run_breast_cancer_experiment(args.output_dir, make_plots=not args.no_plots)
    print((args.output_dir / "summary.txt").read_text())


if __name__ == "__main__":
    main()
