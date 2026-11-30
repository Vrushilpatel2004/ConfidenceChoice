"""Evaluate a first classifier and a backup on one shared held-out test set."""

import numpy as np
import operator


def matched_coverage_mask(confidence, sample_indices, answered_count):
    """Accept exactly k highest-confidence cases; break ties by sample row ID.

    This is a label-free, matched-coverage diagnostic, not a tuned threshold
    for future data. The requested k is fixed before evaluating test labels.
    """
    confidence = np.asarray(confidence)
    sample_indices = np.asarray(sample_indices)
    if confidence.ndim != 1 or sample_indices.ndim != 1:
        raise ValueError("Confidence and sample IDs must be one-dimensional")
    if not np.isfinite(confidence).all() or ((confidence < 0) | (confidence > 1)).any():
        raise ValueError("Confidence must contain finite probabilities")
    try:
        answered_count = operator.index(answered_count)
    except TypeError as error:
        raise ValueError("Answered count must be an integer") from error
    if len(confidence) != len(sample_indices) or len(np.unique(sample_indices)) != len(sample_indices):
        raise ValueError("Confidence and unique sample IDs must have equal length")
    if not 0 <= answered_count <= len(confidence):
        raise ValueError("Answered count must lie between zero and test size")
    order = np.lexsort((sample_indices, -confidence))
    accepted = np.zeros(len(confidence), dtype=bool)
    accepted[order[:answered_count]] = True
    return accepted


def summarize_cascade(y_true, first_predictions, backup_predictions, accepted):
    """Route accepted cases to the first model and all skipped cases to backup.

    Accuracy on an empty subset is None. Combined accuracy always includes
    every test case. Neither classifier is fitted here.
    """
    y_true = np.asarray(y_true)
    first_predictions = np.asarray(first_predictions)
    backup_predictions = np.asarray(backup_predictions)
    accepted = np.asarray(accepted, dtype=bool)
    if not (y_true.shape == first_predictions.shape == backup_predictions.shape == accepted.shape):
        raise ValueError("Labels, predictions, and routing mask must have equal shape")
    if y_true.ndim != 1 or not len(y_true):
        raise ValueError("Expected a nonempty one-dimensional test set")
    skipped = ~accepted
    first_correct = first_predictions == y_true
    backup_correct = backup_predictions == y_true
    combined_correct = np.where(accepted, first_correct, backup_correct)
    recovered = int((skipped & ~first_correct & backup_correct).sum())
    introduced = int((skipped & first_correct & ~backup_correct).sum())
    return {
        "answered": int(accepted.sum()),
        "skipped": int(skipped.sum()),
        "first_coverage": float(accepted.mean()),
        "accepted_accuracy": float(first_correct[accepted].mean()) if accepted.any() else None,
        "first_skipped_accuracy": float(first_correct[skipped].mean()) if skipped.any() else None,
        "backup_skipped_accuracy": float(backup_correct[skipped].mean()) if skipped.any() else None,
        "first_full_accuracy": float(first_correct.mean()),
        "backup_full_accuracy": float(backup_correct.mean()),
        "accepted_correct": int((accepted & first_correct).sum()),
        "first_skipped_correct": int((skipped & first_correct).sum()),
        "backup_skipped_correct": int((skipped & backup_correct).sum()),
        "combined_correct": int(combined_correct.sum()),
        "combined_accuracy": float(combined_correct.mean()),
        "recovered_errors": recovered,
        "introduced_errors": introduced,
        "net_correct": recovered - introduced,
        "delta_vs_first": float(combined_correct.mean() - first_correct.mean()),
        "delta_vs_backup": float(combined_correct.mean() - backup_correct.mean()),
    }
