"""Train and evaluate the six classifiers on shared features."""

from pathlib import Path
from scipy import sparse
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from settings import POSITIVE_LABEL, RANDOM_SEED


def fit_classifier(model, features, labels, balanced_weights):
    """Apply inverse-frequency sample weights when requested by the experiment."""
    if balanced_weights:
        weights = compute_sample_weight("balanced", labels)
        return model.fit(features, labels, sample_weight=weights)
    return model.fit(features, labels)


def build_models(selected, seed=RANDOM_SEED):
    """Use training-fold choices for the tree and KNN and fixed settings elsewhere."""
    return {
        "Decision Tree": DecisionTreeClassifier(
            random_state=seed,
            **selected.get("Decision Tree", {"max_depth": 8, "min_samples_leaf": 20}),
        ),
        "KNN": KNeighborsClassifier(**selected.get("KNN", {"n_neighbors": 11})),
        "SVM": SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=seed),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(
            random_state=seed,
            class_weight="balanced",
            max_depth=14,
            min_samples_leaf=5,
            n_estimators=150,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=seed,
            learning_rate=0.1,
            max_depth=3,
            min_samples_leaf=15,
            n_estimators=150,
        ),
    }


def train_models(X_train, y_train, selected):
    """Apply sample weights only to boosting. SVM and forest use class weights."""
    models = build_models(selected)
    for name, model in models.items():
        print(f"Training {name}...", flush=True)
        features = X_train
        if isinstance(model, GaussianNB) and sparse.issparse(features):
            features = features.toarray()
        fit_classifier(model, features, y_train, isinstance(model, GradientBoostingClassifier))
    return models


LABELS = ("no", POSITIVE_LABEL)


def classification_scores(actual, predicted):
    """Calculate the common metrics for the subscription class."""
    return {
        "acc": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, pos_label=POSITIVE_LABEL, zero_division=0),
        "recall": recall_score(actual, predicted, pos_label=POSITIVE_LABEL, zero_division=0),
        "f1": f1_score(actual, predicted, pos_label=POSITIVE_LABEL, zero_division=0),
    }


def save_confusion_matrix(matrix, save_path, title, *, labels=LABELS):
    """Save a consistently labeled confusion matrix when a path is supplied."""
    if not save_path:
        return

    import matplotlib.pyplot as plt

    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4.5), layout="constrained")
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format="d",
    )
    ax.set_title(title)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def evaluate_classifier(name, model, X_test, y_test, save_path):
    """Use one set of holdout labels for the metrics, matrix and predictions CSV."""
    predicted = model.predict(X_test)
    metrics = classification_scores(y_test, predicted)
    labels = list(model.classes_) if name in ("SVM", "Naive Bayes") else LABELS
    matrix = confusion_matrix(y_test, predicted, labels=labels)
    title = f"KNN (k={model.n_neighbors})" if name == "KNN" else name
    save_confusion_matrix(matrix, save_path, title, labels=labels)
    return predicted, summary_row(name, model, X_test, y_test, metrics)


def summary_row(name, model, X_test, y_test, metrics):
    """Use probabilities or the SVM margin as ranking scores for the positive class."""
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_test)[:, list(model.classes_).index(POSITIVE_LABEL)]
    else:
        scores = model.decision_function(X_test)
    actual = y_test.eq(POSITIVE_LABEL)
    return {
        "Model": name,
        "Accuracy": metrics["acc"],
        "Precision": metrics["precision"],
        "Recall": metrics["recall"],
        "F1": metrics["f1"],
        "ROC AUC": roc_auc_score(actual, scores),
        "Average Precision": average_precision_score(actual, scores),
    }
