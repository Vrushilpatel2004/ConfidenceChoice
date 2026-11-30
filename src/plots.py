"""Export scientific figures from the saved experiment measurements."""

import os
from pathlib import Path
import tempfile

# Use a writable cache in headless/sandbox environments before importing MPL.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "confidencechoice-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_experiment_results(frames, output, dataset_title="Breast Cancer", seeds=(42, 43, 44, 45, 46)):
    """Focused raw/calibrated LR and routed-backup comparisons."""
    from matplotlib.ticker import PercentFormatter

    colors = {"raw": "tab:blue", "calibrated": "tab:orange"}
    first_seed = seeds[0]
    seed_range = str(first_seed) if len(seeds) == 1 else f"{first_seed}–{seeds[-1]}"
    minimum = min(frames["abstention"].accuracy.min(), frames["matched_coverage"].accepted_accuracy.min(),
                  frames["matched_coverage"].combined_accuracy.min(), frames["full_coverage"].accuracy.min())
    accuracy_floor = 0.90 if dataset_title == "Breast Cancer" else max(0, minimum - 0.05)
    abstention = frames["abstention"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for axis, seed in zip(axes, (first_seed, None)):
        subset = abstention if seed is None else abstention[abstention.seed == seed]
        for variant, group in subset.groupby("variant", sort=False):
            curve = group.groupby("threshold")[["coverage", "accuracy"]].mean()
            counts = group.groupby("threshold")["accuracy"].count()
            curve = curve.loc[counts == group.seed.nunique()]
            axis.plot(curve.coverage, curve.accuracy, "o-", label=variant, color=colors[variant])
            if seed is not None:
                for threshold in (0.0, 0.8, 0.99):
                    if threshold not in curve.index:
                        continue
                    point = curve.loc[threshold]
                    offset = (-48, 10 if variant == "raw" else -16) if threshold == 0 else (
                        0, -16 if variant == "raw" else 8
                    )
                    axis.annotate(f"t={threshold:.2f}", (point.coverage, point.accuracy),
                                  xytext=offset,
                                  textcoords="offset points", fontsize=8)
        axis.set(title=f"Seed {first_seed}" if seed is not None else f"Mean across seeds {seed_range}",
                 xlabel="First-model coverage", ylabel="Accuracy among accepted cases", ylim=(accuracy_floor, 1.015))
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=0.25)
        axis.legend()
    fig.suptitle(f"{dataset_title}: logistic regression, fixed confidence thresholds")
    fig.tight_layout()
    fig.savefig(output / "accuracy_coverage.png", dpi=180)
    plt.close(fig)

    matched = frames["matched_coverage"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    # First-stage accuracy is identical for either backup, so use one copy.
    first = matched[matched.backup == "gradient_boosting"]
    for variant, group in first.groupby("variant", sort=False):
        curve = group.groupby("target_coverage")[["first_coverage", "accepted_accuracy"]].mean()
        axes[0].plot(curve.first_coverage, curve.accepted_accuracy, "o-", color=colors[variant], label=variant)
    axes[0].set(title="First model: equal numbers accepted", ylabel="Accepted-case accuracy")
    for axis, backup in zip(axes[1:], ("gradient_boosting", "random_forest")):
        for variant, group in matched[matched.backup == backup].groupby("variant", sort=False):
            curve = group.groupby("target_coverage")[["first_coverage", "combined_accuracy"]].mean()
            axis.plot(curve.first_coverage, curve.combined_accuracy, "o-", color=colors[variant], label=variant)
        axis.set(title=f"Backup: {backup.replace('_', ' ')}", ylabel="Combined-system accuracy")
    for axis in axes:
        axis.set(xlabel="First-model coverage (matched top-k)", ylim=(accuracy_floor, 1.015))
        axis.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=0.25)
        axis.legend()
    fig.suptitle(f"{dataset_title}: matched coverage, seeds {seed_range}; no label-based selection")
    fig.tight_layout()
    fig.savefig(output / "matched_coverage.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    full_means = frames["full_coverage"].groupby("model").accuracy.mean()
    cascade = frames["cascade_thresholds"]
    for axis, variant in zip(axes, ("raw", "calibrated")):
        for backup, color in (("gradient_boosting", "tab:green"), ("random_forest", "tab:red")):
            rows = cascade[(cascade.variant == variant) & (cascade.backup == backup)]
            curve = rows.groupby("threshold").combined_accuracy.mean()
            axis.plot(curve.index, curve, "o-", color=color, label=f"LR → {backup.replace('_', ' ')}")
            axis.axhline(full_means[backup], linestyle=":", color=color, label=f"{backup.replace('_', ' ')} alone")
        first_model = "logistic_regression" if variant == "raw" else "logistic_regression_calibrated"
        axis.axhline(full_means[first_model], color="black", linestyle="--", label="first LR alone")
        axis.axhline(full_means["svm"], color="purple", linestyle="-.", label="SVM alone")
        axis.set(title=f"{variant} first-stage LR", xlabel="Fixed confidence threshold",
                 ylabel="Accuracy on all test cases", ylim=(accuracy_floor, 1.015))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.suptitle(f"{dataset_title}: full-system accuracy, seeds {seed_range} (all cases answered)")
    fig.tight_layout()
    fig.savefig(output / "cascade_accuracy.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(6, 5))
    bins = frames["reliability"]
    for variant, group in bins[bins.seed == first_seed].groupby("variant", sort=False):
        occupied = group[group["count"] > 0]
        axis.plot(occupied.mean_confidence, occupied.fraction_correct, "o-", label=variant, color=colors[variant])
    axis.plot([0, 1], [0, 1], "--", color="gray", label="ideal")
    axis.set(title=f"{dataset_title}: LR reliability, seed {first_seed}\n10 equal-width confidence bins",
             xlabel="Mean confidence", ylabel="Fraction correct", xlim=(0.45, 1.01), ylim=(0, 1.02))
    axis.legend()
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "reliability.png", dpi=180)
    plt.close(fig)
