"""Load the saved split, score customers and explain predictions."""

import hashlib
import json
import threading
from calendar import monthrange
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from settings import EVALUATION_DIR, MODEL_SAVE_DIR, PROCESSED_DIR, TEST_DATA_PATH
from src.shap_explanation import (
    BankMarketingSHAPExplainer,
    load_model,
    predict_positive_proba,
)

MODELS = ["Random Forest", "Gradient Boosting", "SVM", "Decision Tree", "KNN", "Naive Bayes"]
MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
DEFAULT = dict(
    age=39,
    job="management",
    marital="married",
    education="tertiary",
    balance=1500,
    default="no",
    housing="yes",
    loan="no",
    contact="cellular",
    month="may",
    day=15,
    campaign=2,
    previous=0,
    pdays=-1,
    poutcome="unknown",
)
CHOICES = dict(
    job="admin. blue-collar entrepreneur housemaid management retired self-employed services student technician unemployed unknown".split(),
    marital=["married", "single", "divorced"],
    education=["primary", "secondary", "tertiary", "unknown"],
    month=MONTHS,
    contact=["cellular", "telephone", "unknown"],
    poutcome=["unknown", "failure", "other", "success"],
    default=["no", "yes"],
    housing=["no", "yes"],
    loan=["no", "yes"],
)


def validate(profile):
    row = {k: profile[k] for k in DEFAULT}
    for key, options in CHOICES.items():
        if row[key] not in options:
            raise ValueError("Check " + key)
    for key, minimum, maximum in [
        ("age", 18, 100),
        ("balance", -(10**9), 10**9),
        ("campaign", 1, 10000),
        ("previous", 0, 10000),
        ("pdays", -1, 100000),
        ("day", 1, monthrange(2024, MONTHS.index(row["month"]) + 1)[1]),
    ]:
        if type(row[key]) is not int or not minimum <= row[key] <= maximum:
            raise ValueError("Check " + key)
    if row["pdays"] < 0:
        row.update(poutcome="unknown", previous=0)
    elif not row["previous"]:
        raise ValueError("Add at least one earlier call.")
    return row


def score_distribution(scores, positives):
    """100 bins with exact inclusive cutoffs, including scores equal to 1."""
    edges = np.arange(101) / 100
    counts = np.histogram(scores, bins=edges)[0]
    subscribed = np.histogram(scores[positives], bins=edges)[0]
    return {"counts": counts.tolist(), "subscribed": subscribed.tolist()}


def svm_fingerprint():
    # The SVM is slow on a full holdout set. Reuse its histogram only when
    # all three inputs match the exact files used to produce the saved result.
    digest = hashlib.sha256()
    for path in (
        Path(MODEL_SAVE_DIR) / "SVM.pkl",
        Path(PROCESSED_DIR) / "X_test.csv",
        Path(PROCESSED_DIR) / "y_test.csv",
    ):
        digest.update(path.read_bytes())
    return digest.hexdigest()


class Predictor:
    def __init__(self):
        def read(name):
            return pd.read_csv(Path(PROCESSED_DIR) / (name + ".csv"), index_col="source_row_id")

        self.train, self.test = read("X_train"), read("X_test")
        self.raw = pd.read_csv(TEST_DATA_PATH, index_col="source_row_id").loc[self.test.index]
        self.labels = read("y_test").iloc[:, 0].loc[self.test.index]
        self.pipeline = load_model(Path(MODEL_SAVE_DIR) / "preprocessor.joblib")
        scores = pd.read_csv(EVALUATION_DIR / "model_summary.csv")
        preds = pd.read_csv(
            EVALUATION_DIR / "holdout_predictions.csv", index_col="source_row_id"
        ).loc[self.test.index]
        if not preds["Actual"].equals(self.labels):
            raise ValueError("Holdout rows and saved outcomes do not match.")
        matrices = {}
        for name in scores.Model:
            matrices[name] = (
                pd.crosstab(self.labels, preds[name])
                .reindex(index=["no", "yes"], columns=["no", "yes"], fill_value=0)
                .values.tolist()
            )
        self.config = dict(
            models=MODELS,
            default=DEFAULT,
            choices=CHOICES,
            metrics=scores.to_dict("records"),
            confusion=matrices,
            training=len(self.train),
            holdout=len(self.test),
            subscribed=int(
                (read("y_train").iloc[:, 0] == "yes").sum() + (self.labels == "yes").sum()
            ),
        )
        self.lock = threading.Lock()

    @lru_cache(maxsize=6)
    def bundle(self, name):
        if name not in MODELS:
            raise ValueError("Unknown model")
        model = load_model(Path(MODEL_SAVE_DIR) / (name + ".pkl"))
        explainer = BankMarketingSHAPExplainer(model, self.train)
        # Reuse the SVM histogram only for the same model and holdout split.
        if name == "SVM":
            cache = Path(MODEL_SAVE_DIR) / "svm_histogram.json"
            if cache.exists():
                stored = json.loads(cache.read_text())
                if stored["fingerprint"] == svm_fingerprint():
                    return model, explainer, stored["distribution"]
        scores, _ = predict_positive_proba(model, self.test)
        return model, explainer, score_distribution(scores, self.labels.eq("yes").to_numpy())

    def transform(self, profile):
        x = self.pipeline.transform(pd.DataFrame([validate(profile)]))
        if hasattr(x, "toarray"):
            x = x.toarray()
        return pd.DataFrame(x, columns=self.pipeline.get_feature_names_out())[self.train.columns]

    def record(self, idx):
        if not 0 <= idx < len(self.raw):
            raise ValueError("Record number out of range.")
        row = self.raw.iloc[idx]
        return dict(
            position=idx,
            id=int(row.name),
            actual=self.labels.iloc[idx],
            profile={k: type(v)(row[k]) for k, v in DEFAULT.items()},
        )

    def query(self, route, body):
        if route == "records":
            start = int(body.get("start", 0))
            return [self.record(i) for i in range(start, min(start + 10, len(self.raw)))]
        with self.lock:
            model, explain, distribution = self.bundle(body["model"])
            if route == "global":
                size = min(
                    10 if explain.explainer_type == "KernelExplainer" else 500,
                    max(1, int(body["size"])),
                )
                values, _, data = explain.compute_shap_values(self.test, max_samples=size)
                order = np.argsort(-np.abs(values).mean(axis=0), kind="stable")[:25]
                return dict(
                    scale=explain.output_scale,
                    size=len(data),
                    rows=[
                        dict(
                            name=data.columns[i],
                            impact=values[:, i].tolist(),
                            input=data.iloc[:, i].astype(float).tolist(),
                        )
                        for i in order
                    ],
                )
            x = self.transform(body["profile"])
            score, probability = predict_positive_proba(model, x)
            ex, effects = explain.explain_row(x)
            return dict(
                score=float(score[0]),
                probability=probability,
                distribution=distribution,
                base=float(ex.base_values),
                scale=explain.output_scale,
                drivers=effects[["Feature", "Scaled Value", "SHAP Value"]].values.tolist(),
            )
