import unittest
from unittest.mock import patch

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer

from src.baseline import build_models
from src.calibration import calibrate_model
from src.data import DATASETS, load_data, load_dataset
from src.evaluation import probability_metrics, reliability_bins


class DatasetTests(unittest.TestCase):
    def test_three_requested_datasets_are_enabled(self):
        self.assertEqual(DATASETS, ("breast_cancer", "pima", "banknote"))
        with self.assertRaises(ValueError):
            load_dataset("unsupported")

    def test_original_csv_matches_builtin_and_split_protocol(self):
        X, y = load_dataset()
        builtin = load_breast_cancer(as_frame=True)
        np.testing.assert_allclose(X, builtin.data)
        np.testing.assert_array_equal(y, builtin.target)
        for name in DATASETS:
            X, y = load_dataset(name)
            for seed in (42, 43, 44):
                train, cal, test, yt, yc, ye = load_data(name, seed)
                indices = [set(part.index) for part in (train, cal, test)]
                self.assertEqual(len(set.union(*indices)), len(X))
                for i, j in ((0, 1), (0, 2), (1, 2)):
                    self.assertFalse(indices[i] & indices[j])
                for features, labels in ((train, yt), (cal, yc), (test, ye)):
                    self.assertTrue(features.index.equals(labels.index))
                    self.assertEqual(set(labels), set(y))
                    if name != "pima":
                        self.assertFalse(features.isna().any().any())
                self.assertLess(abs(len(train) / len(X) - 0.6), 0.02)


class CalibrationTests(unittest.TestCase):
    def test_calibration_fits_only_supplied_rows_and_cannot_refit_base(self):
        train, cal, test, yt, yc, _ = load_data()
        base = build_models()["logistic_regression"].fit(train, yt)
        original = base.predict_proba(test)
        mean = base[0].mean_.copy()
        coefficients = base[-1].coef_.copy()
        fit = CalibratedClassifierCV.fit
        seen = []

        def recording_fit(estimator, X, y, **kwargs):
            seen.append((X.index.tolist(), np.asarray(y).tolist()))
            return fit(estimator, X, y, **kwargs)

        with patch.object(base, "fit", side_effect=AssertionError("Base must stay frozen")):
            with patch.object(CalibratedClassifierCV, "fit", autospec=True, side_effect=recording_fit):
                calibrated = calibrate_model(base, cal, yc)
        self.assertEqual(seen, [(cal.index.tolist(), yc.tolist())])
        self.assertIs(calibrated.estimator.estimator, base)
        np.testing.assert_array_equal(base[0].mean_, mean)
        np.testing.assert_array_equal(base[-1].coef_, coefficients)
        np.testing.assert_array_equal(base.predict_proba(test), original)
        self.assertFalse(np.allclose(calibrated.predict_proba(test), original))
        np.testing.assert_allclose(calibrated.predict_proba(test).sum(axis=1), 1)


class EvaluationTests(unittest.TestCase):
    def test_binary_metrics_and_empty_reliability_bins(self):
        probabilities = np.array([[0.8, 0.2], [0.6, 0.4]])
        result = probability_metrics([0, 1], probabilities, [0, 1])
        self.assertEqual(result["accuracy"], 0.5)
        self.assertAlmostEqual(result["brier_score"], (0.2 ** 2 + 0.6 ** 2) / 2)
        self.assertAlmostEqual(result["ece_10_bins"], 0.4)
        bins = reliability_bins([0, 1], probabilities, [0, 1])
        self.assertEqual(sum(row["count"] for row in bins), 2)
        self.assertTrue(any(row["mean_confidence"] is None for row in bins))

    def test_multiclass_and_nonconsecutive_labels(self):
        result = probability_metrics([2, 4, 8], np.eye(3), [2, 4, 8])
        self.assertEqual(result["accuracy"], 1)
        self.assertEqual(result["brier_score"], 0)
        self.assertEqual(result["ece_10_bins"], 0)
