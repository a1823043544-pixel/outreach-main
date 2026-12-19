"""Compute and export global and local SHAP explanations for subscription predictions."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from settings import (
    MODEL_SAVE_DIR,
    OUTPUT_DIR,
    POSITIVE_LABEL,
    PROCESSED_DIR,
    RANDOM_SEED,
)

matplotlib.use("Agg")
# Prevent matplotlib 3.8 + pyparsing>=3.3 mathtext ParseException on SHAP $E[f(X)]$ labels
plt.rcParams["text.parse_math"] = False


def load_model(model_path: str | Path) -> Any:
    """Load a trained model (.pkl / .joblib) from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


def get_positive_class_index(estimator: Any, positive_label: Any = POSITIVE_LABEL) -> int:
    """Resolve the index of POSITIVE_LABEL ('yes') inside `estimator.classes_`."""
    classes = getattr(estimator, "classes_", None)
    if classes is None:
        return 1
    classes_list = list(classes)
    if positive_label in classes_list:
        return classes_list.index(positive_label)
    str_classes = [str(c) for c in classes_list]
    if str(positive_label) in str_classes:
        return str_classes.index(str(positive_label))
    if 1 in classes_list:
        return classes_list.index(1)
    return len(classes_list) - 1


def predict_positive_proba(model: Any, X: pd.DataFrame) -> Tuple[np.ndarray, bool]:
    """
    Return (scores_1d, is_true_probability) for POSITIVE_LABEL ('yes').
    Handles classifiers with `predict_proba` (RF, GB, DT, KNN, NB) as well as
    `SVC(probability=False)` via logistic-scaled `decision_function`.
    """
    pos_idx = get_positive_class_index(model, POSITIVE_LABEL)
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, pos_idx], dtype=float), True
    if hasattr(model, "decision_function"):
        raw_scores = np.asarray(model.decision_function(X), dtype=float)
        # Ensure positive direction matches POSITIVE_LABEL
        if pos_idx == 0:
            raw_scores = -raw_scores
        probs = 1.0 / (1.0 + np.exp(-np.clip(raw_scores, -30, 30)))
        return probs, False
    preds = np.asarray(model.predict(X))
    return (preds == POSITIVE_LABEL).astype(float), False


def _unwrap_pipeline(model: Any, X: pd.DataFrame) -> Tuple[Any, pd.DataFrame, Optional[Any]]:
    """If `model` is a scikit-learn Pipeline, separate (estimator, transformed_X, preprocessor)."""
    if hasattr(model, "steps") and len(model.steps) >= 2:
        preprocessor = model[:-1]
        estimator = model.steps[-1][1]
        X_t = preprocessor.transform(X)
        if hasattr(X_t, "toarray"):
            X_t = X_t.toarray()
        try:
            names = list(preprocessor.get_feature_names_out())
        except Exception:
            names = [f"feature_{i}" for i in range(X_t.shape[1])]
        return estimator, pd.DataFrame(X_t, columns=names, index=X.index), preprocessor
    return model, X.copy(), None


def _is_tree_model(estimator: Any) -> bool:
    cls_name = estimator.__class__.__name__.lower()
    return any(
        k in cls_name
        for k in (
            "tree",
            "forest",
            "boosting",
            "xgb",
            "lgbm",
            "lightgbm",
            "catboost",
            "extratrees",
        )
    )


def _is_linear_model(estimator: Any) -> bool:
    cls_name = estimator.__class__.__name__.lower()
    return any(k in cls_name for k in ("logistic", "linear", "ridge", "lasso", "sgdclassifier"))


def _extract_positive_class_shap(
    shap_values: Any, expected_value: Any, pos_idx: int
) -> Tuple[np.ndarray, float]:
    """
    Normalize SHAP outputs across shap==0.45.0 binary classifiers into:
        (2D float array [n_samples, n_features], scalar base_value)
    for POSITIVE_LABEL ('yes').
    """
    if isinstance(shap_values, shap.Explanation):
        vals = shap_values.values
        base = shap_values.base_values
        if vals.ndim == 3:
            vals = vals[:, :, pos_idx]
            base = base[:, pos_idx] if np.ndim(base) > 1 else base[pos_idx]
        base_scalar = float(np.mean(base)) if np.ndim(base) > 0 else float(base)
        return np.asarray(vals, dtype=float), base_scalar

    if isinstance(shap_values, list):
        idx = pos_idx if len(shap_values) > pos_idx else 0
        vals = np.asarray(shap_values[idx], dtype=float)
        if isinstance(expected_value, (list, np.ndarray)) and len(expected_value) > idx:
            base_scalar = float(expected_value[idx])
        else:
            base_scalar = float(np.mean(expected_value))
        return vals, base_scalar

    vals = np.asarray(shap_values, dtype=float)
    if vals.ndim == 3:
        vals = vals[:, :, pos_idx]
    if isinstance(expected_value, (list, np.ndarray)):
        idx = pos_idx if len(expected_value) > pos_idx else 0
        base_scalar = float(expected_value[idx])
    else:
        base_scalar = float(expected_value)
    return vals, base_scalar


class BankMarketingSHAPExplainer:
    """Explain supported classifiers using tree, linear, or kernel SHAP."""

    def __init__(
        self,
        model: Any,
        X_background: pd.DataFrame,
        max_background_samples: int = 100,
    ) -> None:
        self.raw_model = model
        self.estimator, X_bg_proc, self.preprocessor = _unwrap_pipeline(model, X_background)
        self.feature_names = list(X_bg_proc.columns)
        self.pos_idx = get_positive_class_index(self.estimator, POSITIVE_LABEL)

        if len(X_bg_proc) > max_background_samples:
            bg_sample = X_bg_proc.sample(n=max_background_samples, random_state=RANDOM_SEED)
        else:
            bg_sample = X_bg_proc
        self.background_data = bg_sample

        if _is_tree_model(self.estimator):
            self.explainer_type = "TreeExplainer"
            self.explainer = shap.TreeExplainer(self.estimator)
            self.output_scale = (
                "raw log-odds"
                if self.estimator.__class__.__name__ == "GradientBoostingClassifier"
                else "positive-class probability"
            )
        elif _is_linear_model(self.estimator):
            self.explainer_type = "LinearExplainer"
            self.explainer = shap.LinearExplainer(self.estimator, bg_sample)
            self.output_scale = "raw model score"
        else:
            self.explainer_type = "KernelExplainer"
            self.output_scale = (
                "positive-class probability"
                if hasattr(self.estimator, "predict_proba")
                else "sigmoid decision score"
            )
            kmeans_bg = shap.kmeans(bg_sample, min(5, len(bg_sample)))

            def _predict_fn(data: np.ndarray) -> np.ndarray:
                df_in = pd.DataFrame(data, columns=self.feature_names)
                scores, _ = predict_positive_proba(self.estimator, df_in)
                return scores

            self.explainer = shap.KernelExplainer(_predict_fn, kmeans_bg)

    def _transform_input(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.preprocessor is not None:
            X_t = self.preprocessor.transform(X)
            if hasattr(X_t, "toarray"):
                X_t = X_t.toarray()
            return pd.DataFrame(X_t, columns=self.feature_names, index=X.index)
        return X[self.feature_names].copy()

    def compute_shap_values(
        self, X: pd.DataFrame, max_samples: Optional[int] = None
    ) -> Tuple[np.ndarray, float, pd.DataFrame]:
        X_use = (
            X.sample(n=max_samples, random_state=RANDOM_SEED)
            if max_samples is not None and len(X) > max_samples
            else X
        )
        X_proc = self._transform_input(X_use)
        if self.explainer_type == "KernelExplainer":
            # Keep SVM and KNN explanations responsive in the demo.
            raw_vals = self.explainer.shap_values(
                X_proc, nsamples=128, l1_reg="num_features(10)", silent=True
            )
        else:
            raw_vals = self.explainer.shap_values(X_proc)
        shap_vals, base_value = _extract_positive_class_shap(
            raw_vals, getattr(self.explainer, "expected_value", 0.0), self.pos_idx
        )
        return shap_vals, base_value, X_proc

    def plot_summary(
        self,
        X: pd.DataFrame,
        plot_type: str = "dot",
        max_display: int = 15,
        max_samples: int = 200,
        save_path: Optional[str | Path] = None,
        *,
        computed: Optional[Tuple[np.ndarray, float, pd.DataFrame]] = None,
    ) -> plt.Figure:
        """Generate a global SHAP Summary Plot ('dot' beeswarm or 'bar' importance)."""
        effective_samples = (
            min(max_samples, 10) if self.explainer_type == "KernelExplainer" else max_samples
        )
        if computed is None:
            computed = self.compute_shap_values(X, max_samples=effective_samples)
        shap_vals, _, X_proc = computed

        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            shap_vals,
            X_proc,
            plot_type=plot_type,
            max_display=max_display,
            show=False,
        )
        fig = plt.gcf()
        title = (
            "SHAP Global Feature Importance (Mean |SHAP|)"
            if plot_type == "bar"
            else f"SHAP Summary Plot (Positive Class: y = '{POSITIVE_LABEL}')"
        )
        plt.title(title, fontsize=13, pad=12)
        plt.tight_layout()

        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=200, bbox_inches="tight")
        return fig

    def explain_row(self, X_single: pd.DataFrame) -> Tuple[shap.Explanation, pd.DataFrame]:
        """One source of contributions for the dashboard and the saved plot."""
        if len(X_single) != 1:
            X_single = X_single.iloc[[0]]

        shap_vals, base_value, X_proc = self.compute_shap_values(X_single)
        row_shap = shap_vals[0]
        row_data = X_proc.iloc[0]

        explanation = shap.Explanation(
            values=row_shap,
            base_values=base_value,
            data=row_data.values,
            feature_names=list(X_proc.columns),
        )

        contrib_df = (
            pd.DataFrame(
                {
                    "Feature": list(X_proc.columns),
                    "Scaled Value": row_data.values,
                    "SHAP Value": row_shap,
                    "Abs Impact": np.abs(row_shap),
                    "Direction": np.where(row_shap >= 0, "Increases 'yes'", "Decreases 'yes'"),
                }
            )
            .sort_values("Abs Impact", ascending=False)
            .reset_index(drop=True)
        )
        return explanation, contrib_df

    def plot_waterfall(
        self,
        X_single: pd.DataFrame,
        max_display: int = 12,
        save_path: Optional[str | Path] = None,
    ) -> Tuple[plt.Figure, pd.DataFrame]:
        """Generate a local SHAP Waterfall Plot for a single customer (1-row DataFrame)."""
        explanation, contrib_df = self.explain_row(X_single)
        base_value, row_shap = explanation.base_values, explanation.values
        plt.figure(figsize=(10, 6))
        shap.plots.waterfall(explanation, max_display=max_display, show=False)
        fig = plt.gcf()
        # SHAP draws each endpoint with two overlapping math-text tick labels.
        # Use one plain label per endpoint, including when the values coincide.
        for axis in fig.axes[1:]:
            axis.tick_params(axis="x", labeltop=False, labelbottom=False)
        main_axis = fig.axes[0]
        prediction = float(base_value + row_shap.sum())
        main_axis.set_title(f"SHAP Waterfall Plot ({self.output_scale})", fontsize=13, pad=34)
        main_axis.text(
            0.5,
            1.015,
            f"Prediction  f(x) = {prediction:.3f}",
            transform=main_axis.transAxes,
            ha="center",
            va="bottom",
        )
        main_axis.set_xlabel(f"Baseline  E[f(X)] = {base_value:.3f}", labelpad=10)
        fig.tight_layout()

        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=200, bbox_inches="tight")

        return fig, contrib_df


def explain_model(
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    model_name: str = "best_model",
    sample_index: int = 0,
    max_samples: int = 200,
    output_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Save SHAP summary plots, a local waterfall, and a feature contribution table."""
    out_dir = Path(output_dir) if output_dir else Path(OUTPUT_DIR) / "shap"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = model_name.replace(" ", "_")

    explainer = BankMarketingSHAPExplainer(model=model, X_background=X_train)

    summary_dot = out_dir / f"{safe_stem}_shap_summary_beeswarm.png"
    summary_bar = out_dir / f"{safe_stem}_shap_summary_bar.png"
    waterfall_png = out_dir / f"{safe_stem}_shap_waterfall_sample_{sample_index}.png"
    contrib_csv = out_dir / f"{safe_stem}_shap_contributions_sample_{sample_index}.csv"

    fig_dot = explainer.plot_summary(
        X_test, plot_type="dot", max_samples=max_samples, save_path=summary_dot
    )
    plt.close(fig_dot)

    fig_bar = explainer.plot_summary(
        X_test, plot_type="bar", max_samples=max_samples, save_path=summary_bar
    )
    plt.close(fig_bar)

    fig_wf, contrib_df = explainer.plot_waterfall(
        X_test.iloc[[sample_index]], save_path=waterfall_png
    )
    plt.close(fig_wf)
    contrib_df.to_csv(contrib_csv, index=False)

    return {
        "explainer_type": explainer.explainer_type,
        "summary_beeswarm": str(summary_dot),
        "summary_bar": str(summary_bar),
        "waterfall_plot": str(waterfall_png),
        "contributions_csv": str(contrib_csv),
        "top_contributions": contrib_df.head(10),
    }


def _load_processed_matrices() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load saved feature matrices, rebuilding the splits if the matrices are missing."""
    x_train_path = Path(PROCESSED_DIR) / "X_train.csv"
    x_test_path = Path(PROCESSED_DIR) / "X_test.csv"
    if x_train_path.exists() and x_test_path.exists():
        return (
            pd.read_csv(x_train_path, index_col="source_row_id"),
            pd.read_csv(x_test_path, index_col="source_row_id"),
        )
    from src.data_preparation import prepare_data

    X_train, X_test, _, _ = prepare_data()
    return X_train, X_test


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate SHAP Summary Plot and Waterfall Plot for a trained model."
    )
    parser.add_argument(
        "--model-name",
        default="Random Forest",
        help="Model filename stem in models/ (e.g. 'Random Forest', 'Gradient Boosting', 'SVM').",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Optional explicit path to a .pkl/.joblib model (overrides --model-name).",
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="Row position in X_test for the Waterfall Plot.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=200,
        help="Max holdout rows used for the Summary Plot.",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(OUTPUT_DIR, "shap"),
        help="Directory to save exported SHAP PNG and CSV outputs.",
    )
    args = parser.parse_args()

    X_train, X_test = _load_processed_matrices()
    model_path = (
        Path(args.model_path)
        if args.model_path
        else Path(MODEL_SAVE_DIR) / f"{args.model_name}.pkl"
    )
    model = load_model(model_path)

    results = explain_model(
        model=model,
        X_train=X_train,
        X_test=X_test,
        model_name=model_path.stem,
        sample_index=args.sample_index,
        max_samples=args.max_samples,
        output_dir=args.output_dir,
    )
    print(f"[DONE] Explainer:         {results['explainer_type']}")
    print(f"[DONE] Summary (dot):     {results['summary_beeswarm']}")
    print(f"[DONE] Summary (bar):     {results['summary_bar']}")
    print(f"[DONE] Waterfall Plot:    {results['waterfall_plot']}")
    print(f"[DONE] Contributions CSV: {results['contributions_csv']}")


if __name__ == "__main__":
    main()
