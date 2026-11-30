import unittest
import numpy as np

from src.abstention import summarize_abstention


class AbstentionTests(unittest.TestCase):
    def test_values_immediately_below_at_and_above_threshold(self):
        confidence = np.array([np.nextafter(0.8, 0), 0.8, np.nextafter(0.8, 1)])
        probabilities = np.column_stack([confidence, 1 - confidence])
        result = summarize_abstention([0, 0, 0], [0, 0, 0], probabilities, 0.8)
        self.assertEqual(result["answered"], 2)
        self.assertEqual(result["skipped"], 1)
        self.assertEqual(result["accuracy"], 1)

    def test_empty_input_has_no_answers_and_undefined_accuracy(self):
        result = summarize_abstention([], [], np.empty((0, 2)), 0.8)
        self.assertEqual(result, {"answered": 0, "skipped": 0, "coverage": 0, "accuracy": None})

    def test_threshold_boundary_and_answered_accuracy(self):
        result = summarize_abstention(
            [0, 1, 1], [0, 0, 1], [[0.8, 0.2], [0.6, 0.4], [0.1, 0.9]], 0.8
        )
        self.assertEqual(result, {
            "answered": 2, "skipped": 1, "coverage": 2 / 3, "accuracy": 1.0,
        })

    def test_no_answers_has_undefined_accuracy(self):
        result = summarize_abstention([0], [0], [[0.6, 0.4]], 0.8)
        self.assertEqual(result, {
            "answered": 0, "skipped": 1, "coverage": 0.0, "accuracy": None,
        })
