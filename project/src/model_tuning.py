"""Run training-fold comparisons and ensemble experiments."""

import argparse
import time
import pandas as pd
import json
import platform
import joblib
import numpy as np
import sklearn
from joblib import Parallel, delayed
from pathlib import Path
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from settings import (
    ENSEMBLE_OUTPUT_DIR,
    POSITIVE_LABEL,
    RANDOM_SEED,
    SVM_NB_OUTPUT_DIR,
    TARGET_COLUMN,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
    TREE_KNN_OUTPUT_DIR,
)
from src.data_preparation import build_preprocessor, load_raw_splits, sha256
from src.models import (
    LABELS,
    classification_scores,
    fit_classifier,
    save_confusion_matrix,
)


def cross_validate_model(pipeline, X_raw, y_raw, seed, n_splits=5):
    """Return mean positive-class scores from stratified training folds.

    The supplied pipeline refits preprocessing on each fold's training partition.
    """
    scorers = {
        "precision": make_scorer(precision_score, pos_label=POSITIVE_LABEL, zero_division=0),
        "recall": make_scorer(recall_score, pos_label=POSITIVE_LABEL, zero_division=0),
        "f1": make_scorer(f1_score, pos_label=POSITIVE_LABEL, zero_division=0),
    }
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    res = cross_validate(pipeline, X_raw, y_raw, cv=cv, scoring=scorers, n_jobs=1)
    return {k: res[f"test_{k}"].mean() for k in scorers}


def load_raw_training_data():
    """Return raw training predictors and labels, excluding post-call duration."""
    train, _ = load_raw_splits()
    return train.drop(columns=[TARGET_COLUMN, "duration"]), train[TARGET_COLUMN]


def compare_kernels(
    seed=RANDOM_SEED,
    kernels=("linear", "rbf", "poly", "sigmoid"),
    C_values=(0.5, 1.0, 4.0),
    class_weights=(None, "balanced"),
    sample_size=8000,
):
    """Compare kernels and regularization settings with cross-validation on training data.

    Optionally use a stratified subsample and save mean scores to the experiment directory.
    """
    X_raw, y_raw = load_raw_training_data()
    if sample_size is not None and sample_size < len(X_raw):
        X_raw, _, y_raw, _ = train_test_split(
            X_raw, y_raw, train_size=sample_size, stratify=y_raw, random_state=seed
        )

    configs = [(k, 1.0, "balanced") for k in kernels]
    configs += [
        ("rbf", C, cw)
        for C in C_values
        for cw in class_weights
        if not (
            C == 1.0 and cw == "balanced"
        )  # Skip the balanced RBF configuration already in the kernel comparison.
    ]

    rows = []
    for kernel, C, cw in configs:
        start = time.time()
        pipe = Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "svm",
                    SVC(
                        kernel=kernel,
                        C=C,
                        gamma="scale",
                        class_weight=cw,
                        random_state=seed,
                    ),
                ),
            ]
        )
        scores = cross_validate_model(pipe, X_raw, y_raw, seed)
        elapsed = time.time() - start
        rows.append(
            {
                "Kernel": kernel,
                "C": C,
                "class_weight": str(cw),
                "CV_Precision": scores["precision"],
                "CV_Recall": scores["recall"],
                "CV_F1": scores["f1"],
                "Time(s)": round(elapsed, 1),
            }
        )
        print(
            f"[{kernel} C={C} cw={cw}] F1={scores['f1']:.4f} "
            f"Recall={scores['recall']:.4f} time={elapsed:.1f}s"
        )

    return save_comparison(rows, "svm_cv_comparison.csv")


def compare_var_smoothing(
    seed=RANDOM_SEED,
    smoothing_values=(1e-9, 1e-7, 1e-5, 1e-3, 1e-1, 1.0),
):
    """Compare smoothing values with five-fold training CV and save the results."""
    X_raw, y_raw = load_raw_training_data()

    rows = []
    for vs in smoothing_values:
        pipe = Pipeline([("prep", build_preprocessor()), ("nb", GaussianNB(var_smoothing=vs))])
        scores = cross_validate_model(pipe, X_raw, y_raw, seed)
        rows.append(
            {
                "var_smoothing": vs,
                "CV_Precision": scores["precision"],
                "CV_Recall": scores["recall"],
                "CV_F1": scores["f1"],
            }
        )

    return save_comparison(rows, "nb_var_smoothing_cv.csv")


def save_comparison(rows, filename):
    """Save the training-fold results for one comparison."""
    frame = pd.DataFrame(rows)
    SVM_NB_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = SVM_NB_OUTPUT_DIR / filename
    frame.to_csv(path, index=False)
    print(frame.to_string(index=False))
    print(f"Saved to {path}")
    return frame


SEARCH_SPECS = {
    "Decision Tree": (
        {
            "max_depth": [4, 8, 12, None],
            "min_samples_leaf": [5, 20],
            "class_weight": [None, "balanced"],
        },
        DecisionTreeClassifier(random_state=RANDOM_SEED),
    ),
    "KNN": ({"n_neighbors": [5, 11, 21, 31]}, KNeighborsClassifier()),
}


def select_parameters():
    """Select both models by positive-class F1 using raw training rows only."""
    X, y = load_raw_training_data()
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
    scorer = make_scorer(f1_score, pos_label=POSITIVE_LABEL, zero_division=0)
    selected = {}
    records = []
    for name, (param_grid, classifier) in SEARCH_SPECS.items():
        pipeline = Pipeline([("preprocess", build_preprocessor()), ("model", classifier)])
        grid = {f"model__{key}": values for key, values in param_grid.items()}
        search = GridSearchCV(
            pipeline,
            grid,
            scoring=scorer,
            cv=folds,
            refit=False,
            return_train_score=True,
            error_score="raise",
        )
        print(f"Selecting {name} parameters on training folds...", flush=True)
        search.fit(X, y)
        selected[name] = {
            key.removeprefix("model__"): value for key, value in search.best_params_.items()
        }
        evidence = pd.DataFrame(search.cv_results_)[
            [
                "params",
                "mean_train_score",
                "mean_test_score",
                "std_test_score",
                "rank_test_score",
            ]
        ].rename(
            columns={
                "mean_train_score": "mean_fit_f1",
                "mean_test_score": "mean_validation_f1",
                "std_test_score": "std_validation_f1",
                "rank_test_score": "validation_rank",
            }
        )
        evidence.insert(0, "model", name)
        evidence["fit_validation_gap"] = evidence["mean_fit_f1"] - evidence["mean_validation_f1"]
        evidence["selected"] = evidence.index == search.best_index_
        records.append(evidence)
        print(
            f"{name}: {selected[name]}, validation F1={search.best_score_:.4f}",
            flush=True,
        )
    TREE_KNN_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(records, ignore_index=True).to_csv(
        TREE_KNN_OUTPUT_DIR / "tree_knn_cv.csv", index=False
    )
    return selected


OUTPUT_PATH = ENSEMBLE_OUTPUT_DIR
USE_SAMPLE_WEIGHTS = "balanced_sample_weight"
CV_FOLDS = 5

MODEL_SPECS = {
    "Random Forest": (
        RandomForestClassifier,
        {"class_weight": "balanced"},
        {
            "n_estimators": [150],
            "max_depth": [8, 14],
            "min_samples_leaf": [5, 15],
            "class_weight": [None, "balanced"],
        },
    ),
    "Gradient Boosting": (
        GradientBoostingClassifier,
        {USE_SAMPLE_WEIGHTS: True},
        {
            "n_estimators": [150],
            "max_depth": [2, 3],
            "learning_rate": [0.05, 0.1],
            "min_samples_leaf": [15],
            USE_SAMPLE_WEIGHTS: [False, True],
        },
    ),
}


def _configured_model(model, params):
    settings = params.copy()
    balanced_weights = settings.pop(USE_SAMPLE_WEIGHTS, False)
    return clone(model).set_params(**settings), balanced_weights


def _score_cv_candidate(model, params, X_fit, y_fit, X_val, y_val):
    classifier, balanced_weights = _configured_model(model, params)
    fit_classifier(classifier, X_fit, y_fit, balanced_weights)
    return classification_scores(y_val, classifier.predict(X_val))


def tune_best_model(model, param_grid, X_train, y_train, cv=CV_FOLDS, *, jobs=1):
    """Search a grid using raw training features and stratified validation.

    Fit preprocessing and optional balanced sample weights within each fold.
    Return best params by mean positive-class F1 and the candidate/fold scores.
    Ties favor the first listed configuration.
    """
    candidates = list(ParameterGrid(param_grid))
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_SEED)
    rows = []
    with Parallel(n_jobs=jobs) as pool:
        for fold, (fit_rows, val_rows) in enumerate(splitter.split(X_train, y_train), start=1):
            y_fit, y_val = y_train.iloc[fit_rows], y_train.iloc[val_rows]
            preprocessor = build_preprocessor()
            X_fit = preprocessor.fit_transform(X_train.iloc[fit_rows], y_fit)
            X_val = preprocessor.transform(X_train.iloc[val_rows])
            scores = pool(
                delayed(_score_cv_candidate)(model, params, X_fit, y_fit, X_val, y_val)
                for params in candidates
            )
            rows.extend(
                {"candidate": i, "fold": fold, **metrics} for i, metrics in enumerate(scores)
            )
            print(
                f"{type(model).__name__} fold {fold}/{cv}: {len(candidates)} candidates",
                flush=True,
            )

    folds = pd.DataFrame(rows)
    averages = folds.groupby("candidate", sort=True)[["acc", "precision", "recall", "f1"]].agg(
        ["mean", "std"]
    )
    averages.columns = [f"{metric}_{stat}" for metric, stat in averages.columns]
    averages["params"] = [json.dumps(params, sort_keys=True) for params in candidates]
    best_id = int(averages["f1_mean"].idxmax())
    return candidates[best_id], best_id, averages.reset_index(), folds


def _raw_features(frame):
    return frame.drop(columns=[TARGET_COLUMN, "duration"])


def _split_hashes():
    return {Path(path).name: sha256(path) for path in (TRAIN_DATA_PATH, TEST_DATA_PATH)}


def _write_selection(train, jobs):
    X_train, y_train = _raw_features(train), train[TARGET_COLUMN]
    selection = {
        "seed": RANDOM_SEED,
        "cv_folds": CV_FOLDS,
        "selection_metric": "mean CV F1 for yes",
        "train_rows": len(train),
        "positive_label": POSITIVE_LABEL,
        "split_sha256": _split_hashes(),
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "models": {},
    }
    candidate_tables, fold_tables = [], []
    for name, (factory, weighted, grid) in MODEL_SPECS.items():
        model = factory(random_state=RANDOM_SEED)
        weighted_grid = {key: [value] for key, value in weighted.items()}
        params, best_id, candidates, folds = tune_best_model(
            model,
            [{}, weighted_grid, grid],
            X_train,
            y_train,
            jobs=jobs,
        )
        candidate_tables.append(candidates.assign(model=name))
        fold_tables.append(folds.assign(model=name))
        selection["models"][name] = {
            "baseline": {"params": {}, "candidate": 0},
            "class_weighted": {"params": weighted, "candidate": 1},
            "tuned": {"params": params, "candidate": best_id},
            "cv_f1": float(candidates.loc[best_id, "f1_mean"]),
        }
    selection["recommended_model"] = max(
        selection["models"],
        key=lambda name: selection["models"][name]["cv_f1"],
    )
    pd.concat(candidate_tables, ignore_index=True).to_csv(
        OUTPUT_PATH / "cv_candidates.csv", index=False
    )
    pd.concat(fold_tables, ignore_index=True).to_csv(OUTPUT_PATH / "cv_folds.csv", index=False)
    (OUTPUT_PATH / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(
        f"Frozen recommendation by training CV: {selection['recommended_model']}",
        flush=True,
    )


def _evaluate_holdout(train, test):
    selection = json.loads((OUTPUT_PATH / "selection.json").read_text(encoding="utf-8"))
    if selection["split_sha256"] != _split_hashes():
        raise ValueError("Training/test inputs changed since search. Rerun the search first.")

    y_train, y_test = train[TARGET_COLUMN], test[TARGET_COLUMN]
    preprocessor = build_preprocessor()
    train_matrix = preprocessor.fit_transform(_raw_features(train), y_train)
    columns = preprocessor.get_feature_names_out()
    X_train = pd.DataFrame(train_matrix, columns=columns, index=train.index)
    X_test = pd.DataFrame(
        preprocessor.transform(_raw_features(test)), columns=columns, index=test.index
    )
    is_positive = y_test.eq(POSITIVE_LABEL)
    models_dir = OUTPUT_PATH / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    records, curves = [], {}
    for name, (factory, _, _) in MODEL_SPECS.items():
        for stage in ("baseline", "class_weighted", "tuned"):
            candidate = selection["models"][name][stage]
            model, balanced_weights = _configured_model(
                factory(random_state=RANDOM_SEED),
                candidate["params"],
            )
            fit_classifier(model, X_train, y_train, balanced_weights)
            predictions = model.predict(X_test)
            positive_index = list(model.classes_).index(POSITIVE_LABEL)
            scores = model.predict_proba(X_test)[:, positive_index]
            matrix = confusion_matrix(y_test, predictions, labels=LABELS)
            tn, fp, fn, tp = matrix.ravel()
            curves[name, stage] = roc_curve(is_positive, scores)[:2]
            records.append(
                {
                    "model": name,
                    "stage": stage,
                    "candidate": candidate["candidate"],
                    **classification_scores(y_test, predictions),
                    "roc_auc": roc_auc_score(is_positive, scores),
                    "average_precision": average_precision_score(is_positive, scores),
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp,
                }
            )
            if stage == "tuned":
                joblib.dump(model, models_dir / f"{name}.pkl", compress=3)
                save_confusion_matrix(matrix, OUTPUT_PATH / f"{name}_cm.png", name)
            print(f"{name} | {stage} | test F1 {records[-1]['f1']:.4f}", flush=True)

    summary = pd.DataFrame(records)
    summary.to_csv(OUTPUT_PATH / "holdout_metrics.csv", index=False)
    _write_figures(summary, curves, len(y_test))


def _write_figures(summary, curves, test_size):
    import matplotlib.pyplot as plt

    colors = ["#586476", "#B45B16", "#137A73"]
    hatches = ["", "///", "xx"]
    line_styles = ["--", "-.", "-"]
    stages = ["Baseline", "Class weighted", "Tuned"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained", sharey=True)
    fig.suptitle(
        f"Bank marketing | Holdout classification metrics (n = {test_size:,})",
        fontsize=14,
    )
    for ax, (name, group) in zip(axes, summary.groupby("model", sort=False)):
        position = np.arange(3)
        for i, (_, row) in enumerate(group.iterrows()):
            ax.bar(
                position + (i - 1) * 0.24,
                row[["precision", "recall", "f1"]].to_numpy(dtype=float),
                width=0.23,
                color=colors[i],
                hatch=hatches[i],
                edgecolor="#293847",
                label=stages[i],
            )
        ax.set(
            title=name,
            xticks=position,
            xticklabels=["Precision", "Recall", "F1"],
            ylim=(0, 1),
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Score for yes")
    axes[1].legend(loc="upper right", frameon=False)
    fig.savefig(OUTPUT_PATH / "model_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.9), layout="constrained", sharex=True, sharey=True
    )
    fig.suptitle(f"Bank marketing | Holdout ROC curves (n = {test_size:,})", fontsize=14)
    for ax, (name, group) in zip(axes, summary.groupby("model", sort=False)):
        ax.plot([0, 1], [0, 1], color="0.45", linestyle=":", label="Chance")
        for i, (_, row) in enumerate(group.iterrows()):
            fpr, tpr = curves[name, row.stage]
            ax.plot(
                fpr,
                tpr,
                color=colors[i],
                linestyle=line_styles[i],
                linewidth=1.8,
                label=f"{stages[i]} (AUC {row.roc_auc:.3f})",
            )
        ax.set(title=name, xlim=(0, 1), ylim=(0, 1), xlabel="False-positive rate")
        ax.legend(loc="lower right", frameon=False)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("True-positive rate")
    fig.savefig(OUTPUT_PATH / "roc_curves.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(11, 7.2), layout="constrained")
    fig.suptitle("Bank marketing | Holdout confusion matrices (counts)", fontsize=14)
    limit = int(summary[["tn", "fp", "fn", "tp"]].max().max())
    for i, (ax, (_, row)) in enumerate(zip(axes.flat, summary.iterrows())):
        matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
        display = ConfusionMatrixDisplay(matrix, display_labels=LABELS)
        display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        display.im_.set_clim(0, limit)
        for cell, annotation in zip(matrix.flat, display.text_.flat):
            annotation.set_color("white" if cell > limit * 0.55 else "#13253b")
        ax.set_title(f"{row.model} | {stages[i % 3]}", fontsize=10)
        if i < 3:
            ax.set_xlabel("")
        if i % 3:
            ax.set_ylabel("")
    fig.savefig(OUTPUT_PATH / "confusion_matrices.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["search", "evaluate", "svm", "nb", "tree-knn"])
    parser.add_argument(
        "--jobs", type=int, default=4, help="Parallel candidate fits in a training fold"
    )
    args = parser.parse_args()
    experiments = {
        "svm": compare_kernels,
        "nb": compare_var_smoothing,
        "tree-knn": select_parameters,
    }
    if args.phase in experiments:
        experiments[args.phase]()
        return
    if args.phase == "evaluate":
        import matplotlib

        matplotlib.use("Agg")
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    if args.phase == "search":
        train, _ = load_raw_splits()
        _write_selection(train, args.jobs)
    else:
        train, test = load_raw_splits()
        _evaluate_holdout(train, test)


if __name__ == "__main__":
    main()
