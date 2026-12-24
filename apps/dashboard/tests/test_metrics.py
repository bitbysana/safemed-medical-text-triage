import math
import numpy as np
from django.test import SimpleTestCase

from src.text_utils import clean_text
from src import calibration, selective


class CalibrationTests(SimpleTestCase):
    def test_softmax_rows_sum_to_one_for_large_logits(self):
        probs = calibration.softmax([[1000.0, 0.0], [0.0, 0.0]])

        np.testing.assert_allclose(probs.sum(axis=1), 1.0)
        np.testing.assert_allclose(probs[1], [0.5, 0.5])

    def test_ece_is_the_gap_between_confidence_and_accuracy(self):
        probs = np.array([[0.9, 0.1]] * 10)
        labels = np.array([0] * 6 + [1] * 4)

        self.assertAlmostEqual(calibration.expected_calibration_error(probs, labels), 0.3)

    def test_temperature_softens_an_overconfident_model(self):
        logits = np.array([[4.0, 0.0]] * 10)
        labels = np.array([0] * 7 + [1] * 3)
        temperature = calibration.fit_temperature(logits, labels)

        self.assertAlmostEqual(calibration.softmax(logits, temperature)[0, 0], 0.7, places=3)


class SelectiveTests(SimpleTestCase):
    def test_entropy_runs_from_certain_to_uniform(self):
        entropy = selective.predictive_entropy(np.array([[1.0, 0.0], [0.5, 0.5]]))

        self.assertAlmostEqual(entropy[0], 0.0, places=6)
        self.assertAlmostEqual(entropy[1], math.log(2))

    def test_outcomes_are_ranked_from_certain_to_unsure(self):
        doubt = np.array([0.9, 0.1, 0.5])
        correct = np.array([False, True, True])

        self.assertEqual(selective.ranked_outcomes(doubt, correct), "110")

    def test_deferring_the_doubtful_mistake_raises_accuracy(self):
        doubt = np.array([0.1, 0.2, 0.3, 0.9])
        report = selective.deferral_report(doubt, np.zeros(4), np.array([0, 0, 0, 1]), 0.5)

        self.assertEqual(report["defer_rate"], 0.25)
        self.assertEqual(report["accuracy_all"], 0.75)
        self.assertEqual(report["accuracy_kept"], 1.0)
        self.assertEqual(report["errors_caught"], 1.0)

    def test_deferring_everything_has_no_accuracy(self):
        report = selective.deferral_report(np.ones(2), np.zeros(2), np.zeros(2), 0.5)

        self.assertIsNone(report["accuracy_kept"])


class TextTests(SimpleTestCase):
    def test_links_and_spaces_are_normalised(self):
        self.assertEqual(clean_text("see  https://a.com/x \n now"), "see URL now")
