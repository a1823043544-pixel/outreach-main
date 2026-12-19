"""Prepare the data, run exploratory analysis, and evaluate all six classifiers."""

import argparse
from pathlib import Path

import joblib
import matplotlib
import pandas as pd
from sklearn.dummy import DummyClassifier

from settings import MODEL_SAVE_DIR, EVALUATION_DIR
from src.models import train_models
from src.data_preparation import download_data, prepare_data
from src.eda import run_eda
from src.models import evaluate_classifier
from src.model_tuning import select_parameters


def main(*, download=False):
    """Prepare data, generate exploratory outputs, then train and evaluate the classifiers."""
    matplotlib.use("Agg")
    if download:
        download_data()

    output_dir, model_dir = Path(EVALUATION_DIR), Path(MODEL_SAVE_DIR)
    matrix_dir = output_dir / "confusion_matrices"
    matrix_dir.mkdir(parents=True, exist_ok=True)
    print("[1/3] Prepare the shared train/test split", flush=True)
    X_train, X_test, y_train, y_test = prepare_data()
    print(f"Train shape: {X_train.shape}, test shape: {X_test.shape}", flush=True)
    print("[2/3] Run exploratory analysis on training data", flush=True)
    eda = run_eda()
    print(f"Saved {eda['figures']} EDA figures.", flush=True)
    print("[3/3] Train and evaluate all six models", flush=True)
    selected_params = select_parameters()
    fitted_models = train_models(X_train, y_train, selected_params)
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    results = []
    predictions = pd.DataFrame({"Actual": y_test})
    for name, model in {**fitted_models, "Most Frequent Baseline": baseline}.items():
        predicted, row = evaluate_classifier(
            name, model, X_test, y_test, matrix_dir / f"{name}_cm.png"
        )
        predictions[name] = predicted
        results.append(row)
        print(f"{name} holdout F1: {row['F1']:.4f}", flush=True)

    for model_name, model in fitted_models.items():
        joblib.dump(model, model_dir / f"{model_name}.pkl", compress=3)
    predictions.to_csv(output_dir / "holdout_predictions.csv")
    summary = pd.DataFrame(results)
    summary.to_csv(output_dir / "model_summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch the verified UCI dataset if missing.",
    )
    main(download=parser.parse_args().download)
