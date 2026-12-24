import tempfile
import numpy as np
from pathlib import Path
from django.urls import reverse
from unittest.mock import patch
from types import SimpleNamespace
from django.test import SimpleTestCase

import constants

from ..services import predictor

LABELS = {0: "Normal", 1: "Suicidal"}
RULE = {
    "mc_samples": 2,
    "max_length": 32,
    "temperature": 2.0,
    "entropy_threshold": 0.5,
}


class PredictTests(SimpleTestCase):
    url = reverse("predict_statement")

    def post(self, body):
        return self.client.post(self.url, body, content_type="application/json")

    def predict(self, passes, rule=RULE):
        model = SimpleNamespace(config=SimpleNamespace(id2label=LABELS, num_labels=2))
        output = (np.array([2.0, 0.0]), np.array(passes))

        with (
            patch.object(predictor, "model_ready", return_value=True),
            patch.object(predictor, "load_model", return_value=(None, model)),
            patch.object(predictor, "read_result", return_value=rule),
            patch.object(predictor.modeling, "predict_one", return_value=output),
        ):
            return self.post({"text": "I feel fine today"}).json()

    def test_a_sure_model_answers(self):
        data = self.predict([[0.99, 0.01], [0.97, 0.03]])

        self.assertEqual(data["decision"], "answer")
        self.assertEqual(data["label"], "Normal")
        self.assertFalse(data["show_crisis_note"])
        self.assertAlmostEqual(data["confidence"], 0.98)

    def test_an_unsure_model_defers(self):
        data = self.predict([[0.9, 0.1], [0.2, 0.8]])

        self.assertEqual(data["decision"], "defer")
        self.assertEqual(data["classes"][0]["passes"], [0.9, 0.2])

    def test_the_crisis_note_follows_the_suicidal_label(self):
        self.assertTrue(self.predict([[0.1, 0.9], [0.1, 0.9]])["show_crisis_note"])

    def test_there_is_no_decision_without_a_rule(self):
        data = self.predict([[0.9, 0.1], [0.9, 0.1]], rule=None)

        self.assertEqual(data["decision"], "unknown")
        self.assertIsNone(data["doubt_limit"])

    def test_bad_input_is_refused(self):
        for body in ("not json", "[]", {"text": "two words"}, {"text": 5}, {"text": "a b " * 2000}):
            with self.subTest(body=str(body)[:20]):
                self.assertEqual(self.post(body).status_code, 400)

    def test_an_untrained_model_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(constants, "FINETUNED_DIR", Path(directory)):
                response = self.post({"text": "I feel fine today"})

        self.assertEqual(response.status_code, 503)

    def test_get_is_not_allowed(self):
        self.assertEqual(self.client.get(self.url).status_code, 405)
