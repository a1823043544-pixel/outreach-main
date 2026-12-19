"""Regression checks for the presentation workspace."""

import unittest
from pathlib import Path

import numpy as np

from src.prediction import DEFAULT, MODELS, Predictor, validate
from src.shap_explanation import predict_positive_proba


class PresentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.studio = Predictor()

    def test_record_reuses_training_transform(self):
        for i in (0, 1, 19, 501):
            row = self.studio.record(i)
            self.assertNotIn("duration", row["profile"])
            self.assertNotIn("y", row["profile"])
            x = self.studio.transform(row["profile"])
            np.testing.assert_allclose(x.iloc[0], self.studio.test.iloc[i], atol=1e-10)

    def test_six_scores(self):
        for name in MODELS:
            with self.subTest(model=name):
                payload = self.studio.query("score", {"profile": DEFAULT, "model": name})
                score, _ = predict_positive_proba(
                    self.studio.bundle(name)[0], self.studio.transform(DEFAULT)
                )
                self.assertAlmostEqual(payload["score"], score[0])
                self.assertEqual(len(payload["drivers"]), 51)
                if name == "Random Forest":
                    self.assertTrue(0.4 <= score[0] < 0.5)
                    self.assertAlmostEqual(
                        payload["base"] + sum(r[2] for r in payload["drivers"]), score[0]
                    )

    def test_studio_launcher(self):
        base = Path(__file__).resolve().parents[1]
        for name in ("Start Mac.command", "Start Windows.bat"):
            launcher = (base.parent / name).read_text()
            self.assertIn("launcher.py", launcher)
            self.assertIn("project", launcher)
        self.assertTrue((base / "launcher.py").is_file())
        self.assertTrue((base / "dashboard.py").is_file())
        for asset in (
            "index.html",
            "tokens.css",
            "style.css",
            "app.js",
            "charts.js",
            "beeswarm.html",
        ):
            self.assertTrue((base / "studio" / asset).is_file())

    def test_baseline_matrix_keeps_zero_cells(self):
        config = self.studio.config
        matrix = config["confusion"]["Most Frequent Baseline"]
        self.assertEqual(sum(row[1] for row in matrix), 0)
        self.assertEqual(sum(map(sum, matrix)), config["holdout"])
        self.assertEqual(matrix[1][0], self.studio.labels.eq("yes").sum())

    def test_top_eight_and_remainder_reconstruct_score(self):
        response = self.studio.query("score", {"profile": DEFAULT, "model": "Random Forest"})
        changes = [row[2] for row in response["drivers"]]
        self.assertGreater(len(changes), 8)
        self.assertAlmostEqual(
            response["base"] + sum(changes[:8]) + sum(changes[8:]), response["score"]
        )

    def test_history_and_date(self):
        with self.assertRaises(ValueError):
            validate(dict(DEFAULT, day=31, month="feb"))
        self.assertEqual(validate(dict(DEFAULT, previous=4))["previous"], 0)

    def test_full_holdout_counts(self):
        for model in MODELS:
            with self.subTest(model=model):
                estimator, _, distribution = self.studio.bundle(model)
                scores, _ = predict_positive_proba(estimator, self.studio.test)
                positive = self.studio.labels.eq("yes").to_numpy()
                self.assertEqual(sum(distribution["counts"]), len(scores))
                for pct in (10, 40, 50, 63, 90):
                    included = scores >= pct / 100
                    self.assertEqual(sum(distribution["counts"][pct:]), int(included.sum()))
                    self.assertEqual(
                        sum(distribution["subscribed"][pct:]), int((included & positive).sum())
                    )

    def test_score_edges_are_inclusive(self):
        from src.prediction import score_distribution

        scores = np.array([0, 0.399999, 0.4, 0.5, 0.57, 0.9, 1])
        distribution = score_distribution(scores, scores >= 0.5)
        self.assertEqual(sum(distribution["counts"][40:]), 5)
        self.assertEqual(sum(distribution["subscribed"][57:]), 3)
