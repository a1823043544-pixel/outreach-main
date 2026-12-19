"""Automated checks for the bank marketing project."""

import ast
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from streamlit.testing.v1 import AppTest

from settings import (
    BASE_DIR,
    MODEL_SAVE_DIR,
    OUTPUT_DIR,
    POSITIVE_LABEL,
    PROCESSED_DIR,
    RANDOM_SEED,
    RAW_DATA_PATH,
    TARGET_COLUMN,
)
import run_pipeline as workflow
from src import model_tuning
from src.data_preparation import (
    EXPECTED_RAW_SHA256,
    load_raw_data,
    load_raw_splits,
    prepare_data,
    sha256,
)
from src.model_tuning import tune_best_model
from src.data_preparation import NUMERIC_COLUMNS, build_preprocessor, validate_and_clean
from src.shap_explanation import (
    BankMarketingSHAPExplainer,
    load_model,
    predict_positive_proba,
)


MODEL_NAMES = (
    "Decision Tree",
    "KNN",
    "SVM",
    "Naive Bayes",
    "Random Forest",
    "Gradient Boosting",
)
BASELINE = "Most Frequent Baseline"


class DataContractTests(unittest.TestCase):
    """Verify the dataset, train/test split, and preprocessing contract."""

    @classmethod
    def setUpClass(cls):
        cls.X, cls.T, cls.y, cls.z = prepare_data()
        cls.train, cls.test = load_raw_splits()
        cls.pipe = joblib.load(Path(MODEL_SAVE_DIR) / "preprocessor.joblib")

    def test_serialized_feature_builder_uses_the_project_module(self):
        builder = self.pipe.named_steps["features"]
        self.assertEqual(type(builder).__module__, "src.data_preparation")

    def test_local_launch_uses_project_dependencies(self):
        from launcher import environment, available_port
        import socket
        import sys

        with patch("launcher.subprocess.run") as run:
            self.assertEqual(environment(), sys.executable)
            run.assert_not_called()
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", available_port()))

    def test_python_313_starts_isolated_runtime(self):
        import launcher

        with patch.object(launcher.sys, "version_info", (3, 13)), \
             patch("launcher.shutil.which", return_value=launcher.sys.executable), \
             patch("launcher.subprocess.call", return_value=0) as run, \
             self.assertRaises(SystemExit) as result:
            launcher.environment()
        self.assertEqual(result.exception.code, 0)
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--python") + 1], "3.10")
        self.assertEqual(command[-2:], ["python", "launcher.py"])

    def test_source_and_complete_disjoint_split(self):
        self.assertEqual(sha256(RAW_DATA_PATH), EXPECTED_RAW_SHA256)
        self.assertFalse(set(self.X.index) & set(self.T.index))
        self.assertEqual(set(self.X.index) | set(self.T.index), set(range(1, 45212)))
        self.assertEqual((len(self.X), len(self.T)), (36168, 9043))
        self.assertLess(abs(self.y.eq("yes").mean() - self.z.eq("yes").mean()), 0.001)

    def test_modified_raw_snapshot_is_rejected(self):
        with TemporaryDirectory() as temporary:
            bad = Path(temporary) / "bank-full.csv"
            bad.write_text("age;y\n30;yes\n", encoding="utf-8")
            with patch("src.data_preparation.RAW_DATA_PATH", str(bad)):
                with self.assertRaisesRegex(ValueError, "reviewed UCI snapshot"):
                    load_raw_data()

    def test_target_and_duration_excluded_dense_finite_aligned(self):
        self.assertEqual(self.X.columns.tolist(), self.T.columns.tolist())
        self.assertTrue(np.isfinite(self.X.to_numpy()).all())
        self.assertTrue(np.isfinite(self.T.to_numpy()).all())
        self.assertNotIn("duration", self.X.columns)
        self.assertNotIn("y", self.X.columns)
        self.assertNotIn("source_row_id", self.X.columns)
        pd.testing.assert_index_equal(self.X.index, self.y.index)
        self.assertEqual(set(self.y), {"yes", "no"})

    def test_train_only_fitting_and_structural_sentinel(self):
        built = self.pipe.named_steps["features"].transform(self.train.drop(columns="y"))
        self.assertTrue(built.loc[self.train.pdays.eq(-1), "pdays"].isna().all())
        self.assertTrue(built.loc[self.train.pdays.eq(-1), "previously_contacted"].eq(0).all())
        numeric = self.pipe.named_steps["columns"].named_transformers_["numeric"]
        cols = NUMERIC_COLUMNS + ["previously_contacted"]
        expected = built[cols].median().to_numpy()
        np.testing.assert_allclose(numeric.named_steps["imputer"].statistics_, expected)
        imputed = numeric.named_steps["imputer"].transform(built[cols])
        np.testing.assert_allclose(numeric.named_steps["scaler"].mean_, imputed.mean(axis=0))
        self.assertEqual(numeric.named_steps["scaler"].n_samples_seen_, len(self.train))

    def test_inference_unknown_blanks_and_extremes_never_refit(self):
        sample = self.train.drop(columns="y").iloc[:3].copy()
        numeric = self.pipe.named_steps["columns"].named_transformers_["numeric"]
        before = numeric.named_steps["scaler"].mean_.copy()
        sample.loc[sample.index[0], "job"] = "unseen_job"
        sample.loc[sample.index[1], "education"] = np.nan
        sample.loc[sample.index[2], "balance"] = 1e9
        sample.loc[sample.index[0], "pdays"] = np.nan
        result = self.pipe.transform(sample)
        self.assertEqual(result.shape, (3, self.X.shape[1]))
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_array_equal(before, numeric.named_steps["scaler"].mean_)

    def test_raw_duration_is_optional_and_has_no_effect(self):
        sample = self.train.drop(columns="y").iloc[:5]
        changed = sample.copy()
        changed["duration"] = 999999
        np.testing.assert_array_equal(self.pipe.transform(sample), self.pipe.transform(changed))
        np.testing.assert_array_equal(
            self.pipe.transform(sample),
            self.pipe.transform(sample.drop(columns="duration")),
        )

    def test_saved_artifacts_roundtrip_and_reproducibility(self):
        saved = pd.read_csv(Path(PROCESSED_DIR) / "X_train.csv", index_col="source_row_id")
        np.testing.assert_allclose(saved.to_numpy(), self.X.to_numpy(), atol=1e-12)
        transformed = self.pipe.transform(self.test.drop(columns="y"))
        np.testing.assert_allclose(transformed, self.T.to_numpy())
        fresh = clone(self.pipe)
        self.assertFalse(hasattr(fresh.named_steps["columns"], "transformers_"))
        fresh.fit(self.train.drop(columns="y"), self.y)
        np.testing.assert_allclose(fresh.transform(self.test.drop(columns="y")), transformed)

    def test_schema_duplicates_and_target_validation(self):
        raw = load_raw_data()
        doubled = pd.concat([raw.iloc[:5], raw.iloc[:1]])
        clean, n = validate_and_clean(doubled)
        self.assertEqual((len(clean), n), (5, 1))
        bad = raw.iloc[:3].copy()
        bad.loc[bad.index[0], "y"] = "maybe"
        with self.assertRaises(ValueError):
            validate_and_clean(bad)
        with self.assertRaises(ValueError):
            validate_and_clean(raw.drop(columns="age"))

    def test_dense_template_classifier_compatibility_training_only(self):
        # No test labels or holdout metrics used for this interface smoke check.
        ids = self.y.groupby(self.y).head(80).index
        for model in [
            GaussianNB(),
            DecisionTreeClassifier(max_depth=3, random_state=RANDOM_SEED),
        ]:
            model.fit(self.X.loc[ids], self.y.loc[ids])
            self.assertEqual(len(model.predict(self.X.loc[ids[:3]])), 3)


class EDAEvidenceTests(unittest.TestCase):
    """Check the charts and their underlying training-set statistics."""

    @classmethod
    def setUpClass(cls):
        cls.train, _ = load_raw_splits()
        cls.root = Path(OUTPUT_DIR) / "eda"
        cls.findings = json.loads((cls.root / "findings.json").read_text(encoding="utf-8"))

    def test_training_only_traceability(self):
        self.assertEqual(self.findings["n"], len(self.train))
        self.assertEqual(
            self.findings["train_file_sha256"],
            sha256(Path(PROCESSED_DIR) / "train.csv"),
        )
        self.assertEqual(self.findings["yes"], int(self.train.y.eq("yes").sum()))
        self.assertEqual(self.findings["scope"], "training only")

    def test_every_group_has_correct_denominators_and_intervals(self):
        for key, rows in self.findings["group_tables"].items():
            t = pd.DataFrame(rows)
            self.assertEqual(int(t.n.sum()), len(self.train), key)
            self.assertEqual(int(t.yes.sum()), int(self.train.y.eq("yes").sum()), key)
            np.testing.assert_allclose(t.rate, t.yes / t.n)
            self.assertTrue((t.ci_low <= t.rate).all() and (t.rate <= t.ci_high).all(), key)

    def test_natural_orders_and_pairwise_history_scope(self):
        t = pd.read_csv(self.root / "tables/02_age_group.csv")
        self.assertEqual(t.group.tolist(), ["<30", "30-39", "40-49", "50-59", "60-69", "70+"])
        blocks = pd.read_csv(self.root / "tables/15_source_order.csv")
        self.assertEqual(blocks.group.tolist(), [f"Block {i}" for i in range(1, 11)])
        pair = pd.read_csv(self.root / "tables/12_correlation_pair_n.csv", index_col=0)
        self.assertEqual(int(pair.loc["pdays", "age"]), int(self.train.pdays.ge(0).sum()))

    def test_baseline_and_complete_chart_assets(self):
        b = self.findings["always_no_baseline"]
        self.assertAlmostEqual(b["accuracy"], self.train.y.eq("no").mean())
        self.assertEqual((b["recall"], b["f1"]), (0, 0))
        for suffix in ["png", "svg"]:
            self.assertEqual(len(list((self.root / "figures").glob(f"*.{suffix}"))), 15)


class TrainingWorkflowTests(unittest.TestCase):
    """Train and evaluate all six models on a small real-data split."""

    @classmethod
    def setUpClass(cls):
        train, test = load_raw_splits()
        train, test = train.iloc[:900], test.iloc[:400]
        cls.y_train, cls.y_test = train[TARGET_COLUMN], test[TARGET_COLUMN]
        cls.raw_train = train.drop(columns=[TARGET_COLUMN, "duration"])
        raw_test = test.drop(columns=[TARGET_COLUMN, "duration"])
        preprocessor = build_preprocessor().fit(cls.raw_train, cls.y_train)
        columns = preprocessor.get_feature_names_out()
        X_train = pd.DataFrame(
            preprocessor.transform(cls.raw_train),
            columns=columns,
            index=train.index,
        )
        cls.X_test = pd.DataFrame(
            preprocessor.transform(raw_test),
            columns=columns,
            index=test.index,
        )

        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        root = Path(directory.name)
        cls.outputs, cls.models = root / "outputs", root / "models"
        cls.outputs.mkdir()
        cls.models.mkdir()
        cv_dir = cls.outputs / "model_tuning" / "tree_knn"

        stages = Mock()
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(workflow, "EVALUATION_DIR", cls.outputs / "evaluation")
            )
            stack.enter_context(patch.object(workflow, "MODEL_SAVE_DIR", cls.models))
            stack.enter_context(patch.object(model_tuning, "TREE_KNN_OUTPUT_DIR", cv_dir))
            stack.enter_context(
                patch.object(
                    model_tuning,
                    "load_raw_training_data",
                    return_value=(cls.raw_train, cls.y_train),
                )
            )
            for name, options in (
                (
                    "prepare_data",
                    {"return_value": (X_train, cls.X_test, cls.y_train, cls.y_test)},
                ),
                ("run_eda", {"return_value": {"figures": 15}}),
                ("select_parameters", {"wraps": workflow.select_parameters}),
            ):
                stages.attach_mock(
                    stack.enter_context(patch.object(workflow, name, **options)), name
                )
            stack.enter_context(redirect_stdout(StringIO()))
            workflow.main()
        cls.stage_order = [call[0] for call in stages.mock_calls]

        assert not any(item.is_file() for item in cls.outputs.iterdir())
        assert len(list((cls.outputs / "evaluation" / "confusion_matrices").glob("*_cm.png"))) == 7
        cls.cv = pd.read_csv(cv_dir / "tree_knn_cv.csv")
        cls.summary = pd.read_csv(cls.outputs / "evaluation" / "model_summary.csv").set_index(
            "Model"
        )
        cls.predictions = pd.read_csv(
            cls.outputs / "evaluation" / "holdout_predictions.csv", index_col="source_row_id"
        )

    def test_workflow_calls_preparation_eda_and_selection_in_order(self):
        self.assertEqual(self.stage_order, ["prepare_data", "run_eda", "select_parameters"])

    def test_selected_parameters_are_used_in_saved_models(self):
        for name in ("Decision Tree", "KNN"):
            with self.subTest(model=name):
                candidates = self.cv[self.cv["model"].eq(name)]
                choice = candidates[candidates["selected"]]
                self.assertEqual(len(choice), 1)
                self.assertAlmostEqual(
                    choice["mean_validation_f1"].iloc[0],
                    candidates["mean_validation_f1"].max(),
                )
                selected = ast.literal_eval(choice["params"].iloc[0])
                saved_parameters = joblib.load(self.models / f"{name}.pkl").get_params()
                for parameter, value in selected.items():
                    self.assertEqual(saved_parameters[parameter.removeprefix("model__")], value)

    def test_all_six_models_are_saved_and_reproduce_predictions(self):
        self.assertEqual({path.stem for path in self.models.glob("*.pkl")}, set(MODEL_NAMES))
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                model = joblib.load(self.models / f"{name}.pkl")
                pd.testing.assert_series_equal(
                    pd.Series(model.predict(self.X_test), index=self.X_test.index, name=name),
                    self.predictions[name],
                )
                self.assertGreater(
                    (self.outputs / "evaluation" / "confusion_matrices" / f"{name}_cm.png")
                    .stat()
                    .st_size,
                    0,
                )

    def test_ranking_metrics_use_positive_class_scores(self):
        actual = self.y_test.eq(POSITIVE_LABEL)
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                model = joblib.load(self.models / f"{name}.pkl")
                if name == "SVM":
                    scores = model.decision_function(self.X_test)
                else:
                    column = list(model.classes_).index(POSITIVE_LABEL)
                    scores = model.predict_proba(self.X_test)[:, column]
                self.assertAlmostEqual(
                    self.summary.loc[name, "ROC AUC"], roc_auc_score(actual, scores)
                )
                self.assertAlmostEqual(
                    self.summary.loc[name, "Average Precision"],
                    average_precision_score(actual, scores),
                )

    def test_holdout_metrics_and_baseline_match_predictions(self):
        self.assertEqual(set(self.summary.index), {*MODEL_NAMES, BASELINE})
        pd.testing.assert_series_equal(self.predictions["Actual"], self.y_test, check_names=False)
        self.assertTrue(self.predictions[BASELINE].eq(self.y_train.mode().iloc[0]).all())
        for name in (*MODEL_NAMES, BASELINE):
            with self.subTest(model=name):
                predicted = self.predictions[name]
                self.assertAlmostEqual(
                    self.summary.loc[name, "Accuracy"],
                    accuracy_score(self.y_test, predicted),
                )
                for metric, score in (
                    ("Precision", precision_score),
                    ("Recall", recall_score),
                    ("F1", f1_score),
                ):
                    expected = score(
                        self.y_test,
                        predicted,
                        pos_label=POSITIVE_LABEL,
                        zero_division=0,
                    )
                    self.assertAlmostEqual(self.summary.loc[name, metric], expected)
        self.assertEqual(self.summary.loc[BASELINE, "F1"], 0.0)

    def test_ensemble_tuning_scores_all_candidates_in_each_training_fold(self):
        with redirect_stdout(StringIO()):
            best, best_id, candidates, folds = tune_best_model(
                RandomForestClassifier(random_state=RANDOM_SEED),
                {"n_estimators": [2, 3]},
                self.raw_train,
                self.y_train,
                cv=3,
            )
        self.assertEqual(folds.groupby("candidate")["fold"].nunique().to_dict(), {0: 3, 1: 3})
        self.assertAlmostEqual(candidates.loc[best_id, "f1_mean"], candidates["f1_mean"].max())
        self.assertEqual(best, {"n_estimators": [2, 3][best_id]})


class DemoTests(unittest.TestCase):
    """Exercise the packaged models through the Streamlit interface."""

    def open_app(self):
        app = AppTest.from_file(str(Path(BASE_DIR) / "dashboard.py"), default_timeout=90).run()
        self.assertFalse(app.exception, app.exception)
        self.assertFalse(app.error, app.error)
        return app

    def test_dashboard_loads_each_packaged_model(self):
        import json

        app = self.open_app()
        view = app.get("component_instance")[0]
        config = json.loads(view.proto.json_args)["config"]
        self.assertEqual(
            set(config["models"]),
            {"Decision Tree", "KNN", "SVM", "Naive Bayes", "Random Forest", "Gradient Boosting"},
        )
        self.assertEqual(config["holdout"], 9043)

    def test_customer_prediction_and_shap_plots(self):
        from src.prediction import Predictor, DEFAULT

        studio = Predictor()
        row = studio.query("score", {"profile": DEFAULT, "model": "Random Forest"})
        self.assertEqual(round(row["score"] * 100, 1), 44.5)
        sample = studio.query("global", {"model": "Random Forest", "size": 10})
        self.assertEqual(sample["size"], 10)
        for feature in sample["rows"]:
            self.assertEqual(len(feature["impact"]), 10)
            self.assertEqual(len(feature["input"]), 10)


class ShapTests(unittest.TestCase):
    """Verify that tree explanations reconstruct the model output."""

    def test_tree_shap_reconstructs_predictions_on_the_reported_scale(self):
        processed = Path(PROCESSED_DIR)
        background = pd.read_csv(processed / "X_train.csv", index_col="source_row_id", nrows=100)
        examples = pd.read_csv(processed / "X_test.csv", index_col="source_row_id", nrows=4)

        for name in ("Random Forest", "Gradient Boosting"):
            with self.subTest(model=name):
                model = load_model(Path(MODEL_SAVE_DIR) / f"{name}.pkl")
                explainer = BankMarketingSHAPExplainer(model, background)
                values, base, transformed = explainer.compute_shap_values(examples)
                self.assertEqual(values.shape, examples.shape)
                pd.testing.assert_frame_equal(transformed, examples)
                if name == "Gradient Boosting":
                    self.assertEqual(explainer.output_scale, "raw log-odds")
                    expected = model.decision_function(examples)
                else:
                    self.assertEqual(explainer.output_scale, "positive-class probability")
                    expected, is_probability = predict_positive_proba(model, examples)
                    self.assertTrue(is_probability)
                np.testing.assert_allclose(
                    base + values.sum(axis=1), expected, rtol=1e-5, atol=1e-6
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
