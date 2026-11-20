"""Post-hoc calibration of a fitted classifier on held-out calibration rows."""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.utils.validation import check_is_fitted


def calibrate_model(model, X_cal, y_cal):
    """Fit sigmoid calibration only; FrozenEstimator prevents base refitting.

    Callers must supply calibration rows disjoint from training and test rows.
    For multiclass data sklearn fits one-vs-rest sigmoids and normalizes them.
    """
    check_is_fitted(model)
    calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
    return calibrated.fit(X_cal, y_cal)
