import tempfile
from pathlib import Path
from django.urls import reverse
from unittest.mock import patch
from django.test import SimpleTestCase

import constants

PAGES = ("overview", "triage", "results", "failures", "about")


class PageTests(SimpleTestCase):
    def test_every_page_opens(self):
        for name in PAGES:
            with self.subTest(page=name):
                response = self.client.get(reverse(name))

                self.assertEqual(response.status_code, 200)
                self.assertContains(response, 'aria-current="page"')

    def test_pages_explain_what_to_run_when_nothing_is_trained(self):
        with tempfile.TemporaryDirectory() as directory:
            empty = Path(directory)

            with patch.multiple(constants, RESULTS_DIR=empty, FINETUNED_DIR=empty):
                self.assertContains(self.client.get(reverse("overview")), "pipeline.train")
                self.assertContains(self.client.get(reverse("triage")), "pipeline.train")
                self.assertContains(self.client.get(reverse("results")), "pipeline.evaluate")
                self.assertContains(self.client.get(reverse("failures")), "analyze_failures")
