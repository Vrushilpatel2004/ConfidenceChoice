from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.calibration import calibrate_model
from src.cascade import matched_coverage_mask, summarize_cascade
from src.data import DATA_DIR, DATASET_INFO, PIMA_ZERO_MISSING, load_data, load_dataset
from src.download_dataset import BANKNOTE_SHA256
from src.experiment import build_experiment_models, run_dataset_experiment


class DatasetPreprocessingTests(unittest.TestCase):
    def test_pima_sentinel_zeros_and_valid_zero_pregnancies(self):
        raw = pd.read_csv(DATA_DIR / "pima-indians-diabetes.csv")
        X, y = load_dataset("pima")
        self.assertEqual(X.shape, (768, 8))
        pd.testing.assert_series_equal(y, raw.diabetic)
        for column in PIMA_ZERO_MISSING:
            np.testing.assert_array_equal(X[column].isna(), raw[column] == 0)
            pd.testing.assert_series_equal(X.loc[raw[column] != 0, column],
                                           raw.loc[raw[column] != 0, column].astype(float))
        pd.testing.assert_series_equal(X.pregnancies, raw.pregnancies)
        self.assertGreater((X.pregnancies == 0).sum(), 0)
        for column in ("age", "diabetes pedigree function"):
            pd.testing.assert_series_equal(X[column], raw[column])

    def test_banknote_official_bytes_labels_and_metadata(self):
        info = DATASET_INFO["banknote"]
        payload = (DATA_DIR / info["filename"]).read_bytes()
        self.assertEqual(hashlib.sha256(payload).hexdigest(), BANKNOTE_SHA256)
        metadata = json.loads((DATA_DIR / "banknote_source.json").read_text())
        self.assertEqual(metadata["source_url"], info["source_url"])
        self.assertTrue(metadata["source_url"].startswith("https://archive.ics.uci.edu/"))
        self.assertEqual(metadata["raw_sha256"], BANKNOTE_SHA256)
        self.assertEqual(metadata["class_labels"], {"0": "genuine", "1": "forged"})
        X, y = load_dataset("banknote")
        self.assertEqual(X.shape, (1372, 4))
        self.assertEqual(y.value_counts().to_dict(), {0: 762, 1: 610})
        self.assertFalse(X.isna().any().any())

    def test_banknote_missing_or_modified_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("src.data.DATA_DIR", root):
                with self.assertRaises(FileNotFoundError):
                    load_dataset("banknote")
                (root / DATASET_INFO["banknote"]["filename"]).write_text("1,2,3,4,0\n")
                with self.assertRaisesRegex(ValueError, "verified official UCI"):
                    load_dataset("banknote")

    def test_dataset_sizes_and_stratified_splits_for_every_seed(self):
        for dataset, sizes in (("breast_cancer", (341, 114, 114)),
                               ("pima", (460, 154, 154)), ("banknote", (822, 275, 275))):
            X, y = load_dataset(dataset)
            for seed in range(42, 47):
                train, cal, test, yt, yc, ye = load_data(dataset, seed)
                self.assertEqual(tuple(map(len, (train, cal, test))), sizes)
                parts = [set(part.index) for part in (train, cal, test)]
                self.assertEqual(set.union(*parts), set(X.index))
                for i, j in ((0, 1), (0, 2), (1, 2)):
                    self.assertFalse(parts[i] & parts[j])
                for labels in (yt, yc, ye):
                    self.assertEqual(set(labels), set(y))
                    self.assertLess(abs(labels.mean() - y.mean()), 0.015)

    def test_svm_cv_fits_imputation_and_scaling_inside_each_training_fold(self):
        train, cal, test, yt, _, _ = load_data("pima")
        svm = build_experiment_models(42, "pima")["svm"]
        imputer_fit = SimpleImputer.fit
        scaler_fit = StandardScaler.fit
        seen_indices, expected_matrices, scaler_means = [], [], []

        def record_imputer(estimator, X, y=None, **kwargs):
            self.assertTrue(set(X.index) <= set(train.index))
            self.assertFalse(set(X.index) & set(cal.index))
            self.assertFalse(set(X.index) & set(test.index))
            result = imputer_fit(estimator, X, y, **kwargs)
            np.testing.assert_allclose(estimator.statistics_, X.median())
            seen_indices.append(tuple(X.index))
            expected_matrices.append(X.fillna(X.median()).to_numpy())
            return result

        def record_scaler(estimator, X, y=None, **kwargs):
            np.testing.assert_allclose(X, expected_matrices[-1])
            self.assertTrue(np.isfinite(X).all())
            result = scaler_fit(estimator, X, y, **kwargs)
            np.testing.assert_allclose(estimator.mean_, np.asarray(X).mean(axis=0))
            scaler_means.append(estimator.mean_.copy())
            return result

        with patch.object(SimpleImputer, "fit", autospec=True, side_effect=record_imputer):
            with patch.object(StandardScaler, "fit", autospec=True, side_effect=record_scaler):
                svm.fit(train, yt)
                svm.predict_proba(cal)
                svm.predict_proba(test)
        expected = [tuple(train.index[index]) for index, _ in
                    StratifiedKFold(5, shuffle=True, random_state=42).split(train, yt)]
        self.assertCountEqual(seen_indices, [*expected, tuple(train.index)])
        self.assertEqual(len(scaler_means), 6)


class MultiDatasetExperimentTests(unittest.TestCase):
    def test_pima_fit_and_calibration_rows_and_all_model_imputers(self):
        train, cal, test, yt, yc, _ = load_data("pima")
        models = build_experiment_models(42, "pima")
        seen, seen_cal = [], []

        def fitted(name, original):
            def fit(X, y):
                pd.testing.assert_frame_equal(X, train)
                pd.testing.assert_series_equal(y, yt)
                seen.append(name)
                return original(X, y)
            return fit

        def fit_calibration(base, X, y):
            pd.testing.assert_frame_equal(X, cal)
            pd.testing.assert_series_equal(y, yc)
            medians = base.named_steps["simpleimputer"].statistics_.copy()
            before = base.predict_proba(test)
            calibrated = calibrate_model(base, X, y)
            np.testing.assert_array_equal(base.named_steps["simpleimputer"].statistics_, medians)
            np.testing.assert_array_equal(base.predict_proba(test), before)
            seen_cal.append(len(X))
            return calibrated

        with tempfile.TemporaryDirectory() as directory:
            with ExitStack() as stack:
                for name, model in models.items():
                    stack.enter_context(patch.object(model, "fit", side_effect=fitted(name, model.fit)))
                frames = run_dataset_experiment("pima", directory, seeds=[42], make_plots=False,
                    model_factory=lambda seed: models, calibration_fit=fit_calibration)
            self.assertEqual(seen_cal, [154])
            self.assertCountEqual(seen, ["logistic_regression", "random_forest", "svm", "gradient_boosting"])
            checks = json.loads((Path(directory) / "checks.json").read_text())[0]
            settings = json.loads((Path(directory) / "settings.json").read_text())
            self.assertEqual(settings["model_parameters"]["42:logistic_regression"]["simpleimputer__missing_values"], "nan")
            json.dumps(settings, allow_nan=False)
            for name in seen:
                np.testing.assert_allclose(checks["preprocessing"][name]["imputation_medians"], train.median())
            self.assertTrue((frames["full_coverage"].test_count == 154).all())

    def test_saved_routing_recomputes_for_pima_and_banknote(self):
        for dataset in ("pima", "banknote"):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as directory:
                frames = run_dataset_experiment(dataset, directory, seeds=[42], make_plots=False)
                predictions = pd.read_csv(Path(directory) / "test_predictions.csv")
                routing = frames["routing"]
                size = len(load_data(dataset)[2])
                self.assertEqual(len(predictions), size)
                self.assertEqual(len(frames["full_coverage"]), 5)
                self.assertTrue((frames["matched_calibration_comparison"].answered_delta == 0).all())
                for source, policy, key in (("cascade_thresholds", "threshold", "threshold"),
                                             ("matched_coverage", "matched", "target_coverage")):
                    for row in frames[source].itertuples():
                        setting = getattr(row, key)
                        selected = routing[(routing.variant == row.variant) & (routing.policy == policy)
                                           & (routing.setting == setting)]
                        np.testing.assert_array_equal(selected.sample_index, predictions.sample_index)
                        accepted = selected.accepted.to_numpy()
                        name = "logistic_regression" + ("_calibrated" if row.variant == "calibrated" else "")
                        confidence = predictions[f"{name}_confidence"].to_numpy()
                        expected = (confidence >= setting if policy == "threshold" else
                                    matched_coverage_mask(confidence, predictions.sample_index,
                                                          int(np.floor(setting * size + 0.5))))
                        np.testing.assert_array_equal(accepted, expected)
                        values = summarize_cascade(predictions.y_true, predictions[f"{name}_prediction"],
                                                   predictions[f"{row.backup}_prediction"], accepted)
                        for metric, value in values.items():
                            if value is None:
                                self.assertTrue(pd.isna(getattr(row, metric)))
                            else:
                                self.assertAlmostEqual(getattr(row, metric), value)
