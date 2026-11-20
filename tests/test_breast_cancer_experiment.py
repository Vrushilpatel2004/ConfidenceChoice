from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.breast_cancer_experiment import (
    BACKUPS, MATCHED_COVERAGES, THRESHOLDS,
    build_breast_cancer_models, run_breast_cancer_experiment,
)
from src.calibration import calibrate_model
from src.cascade import matched_coverage_mask, summarize_cascade
from src.data import load_data, load_dataset


class CascadeTests(unittest.TestCase):
    def test_recovered_and_introduced_errors_can_cancel(self):
        result = summarize_cascade([0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 0],
                                   [True, False, False, False])
        self.assertEqual(result["accepted_accuracy"], 1)
        self.assertEqual(result["first_skipped_accuracy"], 1 / 3)
        self.assertEqual(result["backup_skipped_accuracy"], 1 / 3)
        self.assertEqual(result["recovered_errors"], 1)
        self.assertEqual(result["introduced_errors"], 1)
        self.assertEqual(result["net_correct"], 0)
        self.assertEqual(result["combined_accuracy"], 0.5)
        self.assertEqual(result["delta_vs_first"], 0)

    def test_no_skips_and_all_skips(self):
        no_skips = summarize_cascade([0, 1], [0, 0], [0, 1], [True, True])
        self.assertIsNone(no_skips["first_skipped_accuracy"])
        self.assertIsNone(no_skips["backup_skipped_accuracy"])
        self.assertEqual(no_skips["combined_accuracy"], 0.5)
        all_skips = summarize_cascade([0, 1], [0, 0], [0, 1], [False, False])
        self.assertIsNone(all_skips["accepted_accuracy"])
        self.assertEqual(all_skips["combined_accuracy"], 1)
        self.assertEqual(all_skips["combined_accuracy"], all_skips["backup_full_accuracy"])

    def test_matched_coverage_ties_use_ids_and_are_order_independent(self):
        accepted = matched_coverage_mask([0.8, 0.8, 0.8, 0.9], [8, 2, 4, 6], 2)
        np.testing.assert_array_equal(accepted, [False, True, False, True])
        accepted = matched_coverage_mask([0.9, 0.8, 0.8, 0.8], [6, 4, 8, 2], 2)
        np.testing.assert_array_equal(accepted, [True, False, False, True])
        self.assertFalse(matched_coverage_mask([0.8], [1], 0).any())
        self.assertTrue(matched_coverage_mask([0.8], [1], 1).all())


class BreastCancerExperimentTests(unittest.TestCase):
    def test_fitting_rows_and_recomputed_routing_outputs(self):
        train, cal, test, yt, yc, ye = load_data()
        fit_calls = []
        calibration_calls = []
        models = build_breast_cancer_models(42)

        def record_fit(name, original):
            def fit(X, y):
                pd.testing.assert_frame_equal(X, train)
                pd.testing.assert_series_equal(y, yt)
                fit_calls.append(name)
                return original(X, y)
            return fit

        def record_calibration(model, X, y):
            pd.testing.assert_frame_equal(X, cal)
            pd.testing.assert_series_equal(y, yc)
            calibration_calls.append(X.index.tolist())
            return calibrate_model(model, X, y)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with ExitStack() as stack:
                for name, model in models.items():
                    stack.enter_context(patch.object(model, "fit", side_effect=record_fit(name, model.fit)))
                stack.enter_context(patch("src.breast_cancer_experiment.build_breast_cancer_models", return_value=models))
                stack.enter_context(patch("src.breast_cancer_experiment.calibrate_model", side_effect=record_calibration))
                frames = run_breast_cancer_experiment(output, seeds=[42], make_plots=False)
            self.assertEqual(sorted(fit_calls), ["gradient_boosting", "logistic_regression", "random_forest", "svm"])
            self.assertEqual(calibration_calls, [cal.index.tolist()])
            self.assertEqual(len(frames["full_coverage"]), 5)
            self.assertEqual(len(frames["cascade_thresholds"]), 2 * 2 * len(THRESHOLDS))
            self.assertEqual(len(frames["matched_coverage"]), 2 * 2 * len(MATCHED_COVERAGES))
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["splits"][0]["train_indices"], train.index.tolist())
            predictions = pd.read_csv(output / "test_predictions.csv")
            np.testing.assert_array_equal(predictions.sample_index, test.index)
            np.testing.assert_array_equal(predictions.y_true, ye)
            raw_rows = frames["abstention"].query("variant == 'raw'")
            self.assertEqual(raw_rows.answered.tolist(), [114, 110, 107, 103, 94, 86, 72])
            self.assertAlmostEqual(raw_rows.iloc[0].accuracy, 112 / 114)
            for name in ("logistic_regression", "logistic_regression_calibrated", *BACKUPS, "svm"):
                accuracy = (predictions[f"{name}_prediction"] == predictions.y_true).mean()
                saved = frames["full_coverage"].query("model == @name").iloc[0]
                self.assertEqual(saved.accuracy, accuracy)
            route = pd.read_csv(output / "routing.csv")
            for source, policy, setting_column in (("cascade_thresholds", "threshold", "threshold"),
                                                    ("matched_coverage", "matched", "target_coverage")):
                for row in frames[source].itertuples():
                    setting = getattr(row, setting_column)
                    selected = route[(route.variant == row.variant) & (route.policy == policy)
                                     & (route.setting == setting)]
                    np.testing.assert_array_equal(selected.sample_index, predictions.sample_index)
                    accepted = selected.accepted.to_numpy()
                    first_name = "logistic_regression" + ("_calibrated" if row.variant == "calibrated" else "")
                    first = predictions[f"{first_name}_prediction"].to_numpy()
                    backup = predictions[f"{row.backup}_prediction"].to_numpy()
                    confidence = predictions[f"{first_name}_confidence"].to_numpy()
                    if policy == "threshold":
                        np.testing.assert_array_equal(accepted, confidence >= setting)
                    else:
                        count = int(np.floor(setting * len(predictions) + 0.5))
                        self.assertEqual(accepted.sum(), count)
                    result = summarize_cascade(predictions.y_true, first, backup, accepted)
                    for metric, value in result.items():
                        if value is None:
                            self.assertTrue(pd.isna(getattr(row, metric)))
                        else:
                            self.assertAlmostEqual(getattr(row, metric), value)
                    self.assertAlmostEqual(row.delta_vs_first, row.net_correct / 114)
            matched = frames["matched_coverage"]
            for target in MATCHED_COVERAGES:
                counts = matched[matched.target_coverage == target].answered
                self.assertEqual(counts.nunique(), 1)
            pairs = frames["matched_calibration_comparison"]
            self.assertTrue((pairs.answered_delta == 0).all())
            np.testing.assert_allclose(pairs.combined_accuracy_delta,
                                       pairs.combined_accuracy_calibrated - pairs.combined_accuracy_raw)
            outcomes = frames["cascade_outcomes"]
            self.assertTrue((outcomes.better_than_first + outcomes.ties_first + outcomes.worse_than_first == 1).all())

    def test_split_matches_original_protocol_for_all_five_seeds(self):
        X, y = load_dataset()
        for seed in range(42, 47):
            dev, test, yd, ye = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
            train, cal, yt, yc = train_test_split(dev, yd, test_size=0.25, random_state=seed, stratify=yd)
            actual = load_data(random_state=seed)
            for observed, expected in zip(actual, (train, cal, test, yt, yc, ye)):
                self.assertTrue(observed.equals(expected))
