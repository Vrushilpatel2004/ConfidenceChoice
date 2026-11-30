"""Binary and multiclass test metrics and top-label reliability bins."""

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss


def aggregate(frame, keys, metrics):
    """Means, sample SDs (ddof=1), and nonempty counts within each group."""
    result = frame.groupby(keys, sort=False)[metrics].agg(["mean", "std", "count"])
    result.columns = [f"{metric}_{stat}" for metric, stat in result.columns]
    return result.reset_index()


def reliability_bins(y_true, probabilities, classes, n_bins=10):
    """Equal-width bins of max probability versus predicted-label correctness."""
    probabilities = np.asarray(probabilities)
    confidence = probabilities.max(axis=1)
    predicted = np.asarray(classes)[probabilities.argmax(axis=1)]
    correct = predicted == np.asarray(y_true)
    assignments = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    rows = []
    for bin_index in range(n_bins):
        mask = assignments == bin_index
        count = int(mask.sum())
        rows.append({
            "bin": bin_index,
            "lower": bin_index / n_bins,
            "upper": (bin_index + 1) / n_bins,
            "count": count,
            "mean_confidence": float(confidence[mask].mean()) if count else None,
            "fraction_correct": float(correct[mask].mean()) if count else None,
        })
    return rows


def probability_metrics(y_true, probabilities, classes):
    """Brier uses half the multiclass squared-error sum (binary convention).

    All predictions are argmax probability, including the SVM baseline.
    ECE is top-label ECE with ten equal-width bins, not classwise calibration.
    """
    probabilities = np.asarray(probabilities)
    classes = np.asarray(classes)
    y_true = np.asarray(y_true)
    predicted = classes[probabilities.argmax(axis=1)]
    one_hot = (y_true[:, None] == classes[None, :]).astype(float)
    bins = reliability_bins(y_true, probabilities, classes)
    ece = sum(row["count"] * abs(row["mean_confidence"] - row["fraction_correct"])
              for row in bins if row["count"]) / len(y_true)
    return {
        "accuracy": accuracy_score(y_true, predicted),
        "balanced_accuracy": balanced_accuracy_score(y_true, predicted),
        "log_loss": log_loss(y_true, probabilities, labels=classes),
        "brier_score": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1) / 2)),
        "ece_10_bins": float(ece),
    }
