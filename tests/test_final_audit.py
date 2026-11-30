import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.audit import audit_dataset
from src.cascade import matched_coverage_mask, summarize_cascade
from src.comparison import build_comparison, comparison_tables, summarize
from src.data import DATASETS
from src.experiment import run_dataset_experiment


class AccountingTests(unittest.TestCase):
    def test_correct_answer_identity_and_both_error_directions(self):
        y = np.array([0, 1, 0, 1])
        first = np.array([0, 0, 1, 1])
        backup = np.array([1, 1, 1, 0])
        accepted = np.array([True, False, False, False])
        result = summarize_cascade(y, first, backup, accepted)
        self.assertEqual(result["accepted_correct"], 1)
        self.assertEqual(result["first_skipped_correct"], 1)
        self.assertEqual(result["backup_skipped_correct"], 1)
        self.assertEqual(result["combined_correct"], 2)
        self.assertEqual(result["combined_correct"], result["accepted_correct"] + result["backup_skipped_correct"])
        self.assertEqual(result["recovered_errors"], 1)
        self.assertEqual(result["introduced_errors"], 1)
        self.assertEqual(result["net_correct"], 0)

    def test_invalid_matched_counts_ids_and_scores_are_rejected(self):
        for count in (-1, 3, 1.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                matched_coverage_mask([0.8, 0.9], [1, 2], count)
        for scores, indices in (([0.8, 0.9], [1, 1]), ([np.nan, 0.9], [1, 2]),
                                ([[0.8], [0.9]], [1, 2]), ([1.2, 0.9], [1, 2])):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                matched_coverage_mask(scores, indices, 1)

    def test_empty_subsets_do_not_become_zero_in_summaries(self):
        frame = pd.DataFrame({"dataset": ["example", "example"], "seed": [42, 43], "accuracy": [0.5, np.nan]})
        result = summarize(frame, ["dataset"], ["accuracy"], nullable=["accuracy"]).iloc[0]
        self.assertEqual(result.seed_count, 2)
        self.assertEqual(result.accuracy_count, 1)
        self.assertEqual(result.accuracy_mean, 0.5)
        self.assertTrue(pd.isna(result.accuracy_std))


class SavedOutputAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        for dataset in DATASETS:
            run_dataset_experiment(dataset, cls.root / dataset, seeds=[42, 43], make_plots=False)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_all_datasets_pass_saved_prediction_audit_and_comparison_export(self):
        outputs = build_comparison(self.root)
        self.assertEqual(len(outputs), 8)
        self.assertEqual(len(outputs["standalone_accuracy"]), 15)
        self.assertEqual(len(outputs["standalone_differences"]), 3 * 2 * 7 * 2 * 5)
        self.assertEqual(len(outputs["matched_pairs"]), 3 * 2 * 6 * 2)
        for name, frame in outputs.items():
            self.assertEqual(set(frame.dataset), set(DATASETS), name)
        metadata = json.loads((self.root / "comparison" / "metadata.json").read_text())
        self.assertEqual(metadata["dataset_pooling"].split(';')[0], "none")
        self.assertEqual(metadata["output_rows"]["matched_paired_summary"], 36)

    def test_shuffled_routing_is_joined_by_case_id(self):
        with tempfile.TemporaryDirectory() as directory:
            clone = Path(directory) / "pima"
            shutil.copytree(self.root / "pima", clone)
            route = pd.read_csv(clone / "routing.csv").sample(frac=1, random_state=8)
            route.to_csv(clone / "routing.csv", index=False)
            _, report = audit_dataset(clone, write_report=False)
            self.assertTrue(report["passed"])

    def test_tampered_counts_case_ids_empty_accuracy_and_errors_are_detected(self):
        def wrong_count(frame):
            frame.loc[0, "accepted_correct"] += 1

        def wrong_case(frame):
            frame.loc[0, "sample_index"] = 999999

        def zero_empty_subset(frame):
            frame.loc[frame.threshold == 0, "backup_skipped_accuracy"] = 0

        def wrong_introduced(frame):
            index = frame.index[frame.introduced_errors > 0][0]
            frame.loc[index, "introduced_errors"] = 0

        def wrong_matched_count(frame):
            frame.loc[0, "answered"] += 1

        changes = (("cascade_thresholds", wrong_count), ("routing", wrong_case),
                   ("cascade_thresholds", zero_empty_subset), ("cascade_thresholds", wrong_introduced),
                   ("matched_coverage", wrong_matched_count))
        for name, mutate in changes:
            with self.subTest(change=mutate.__name__), tempfile.TemporaryDirectory() as directory:
                clone = Path(directory) / "breast_cancer"
                shutil.copytree(self.root / "breast_cancer", clone)
                path = clone / f"{name}.csv"
                frame = pd.read_csv(path)
                mutate(frame)
                frame.to_csv(path, index=False)
                with self.assertRaises(AssertionError):
                    audit_dataset(clone, write_report=False)

    def test_standalone_differences_are_paired_before_sample_sd(self):
        names = ("full_coverage", "abstention", "cascade_thresholds", "calibration_metrics",
                 "matched_coverage", "matched_calibration_comparison")
        frames = {name: pd.read_csv(self.root / "pima" / f"{name}.csv").assign(dataset="pima") for name in names}
        # Synthetic anticorrelated pairs expose SD-of-differences mistakes.
        full = frames["full_coverage"]
        full.loc[full.model == "svm", "correct"] = [110, 100]
        fixed = frames["cascade_thresholds"]
        mask = (fixed.variant == "raw") & (fixed.threshold == 0.8) & (fixed.backup == "random_forest")
        fixed.loc[mask, "combined_correct"] = [90, 120]
        output = comparison_tables(frames)["standalone_differences"]
        row = output[(output.variant == "raw") & (output.threshold == 0.8)
                     & (output.backup == "random_forest") & (output.standalone_model == "svm")].iloc[0]
        self.assertAlmostEqual(row.delta_accuracy_mean, 0)
        self.assertAlmostEqual(row.delta_accuracy_std, np.sqrt(800) / 154)
        self.assertEqual((row.wins, row.ties, row.losses), (1, 0, 1))

    def test_matched_calibration_differences_use_seed_pairs(self):
        names = ("full_coverage", "abstention", "cascade_thresholds", "calibration_metrics",
                 "matched_coverage", "matched_calibration_comparison")
        frames = {name: pd.read_csv(self.root / "pima" / f"{name}.csv").assign(dataset="pima") for name in names}
        pairs = frames["matched_calibration_comparison"]
        mask = (pairs.target_coverage == 0.8) & (pairs.backup == "random_forest")
        for metric in ("accepted_accuracy", "combined_accuracy"):
            pairs.loc[mask, f"{metric}_raw"] = [0.6, 0.9]
            pairs.loc[mask, f"{metric}_calibrated"] = [0.8, 0.7]
            pairs.loc[mask, f"{metric}_delta"] = [0.2, -0.2]
        output = comparison_tables(frames)["matched_paired_summary"]
        row = output[(output.target_coverage == 0.8) & (output.backup == "random_forest")].iloc[0]
        self.assertAlmostEqual(row.combined_accuracy_delta_mean, 0)
        self.assertAlmostEqual(row.combined_accuracy_delta_std, np.sqrt(0.08))
        self.assertEqual((row.combined_wins, row.combined_ties, row.combined_losses), (1, 0, 1))
