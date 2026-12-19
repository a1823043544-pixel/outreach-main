"""Shared paths, random seed, and target labels."""

import os
from pathlib import Path

RANDOM_SEED = 42

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "bank-full.csv")
TRAIN_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "train.csv")
TEST_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "test.csv")

MODEL_SAVE_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
EVALUATION_DIR = Path(OUTPUT_DIR) / "evaluation"
MODEL_TUNING_DIR = Path(OUTPUT_DIR) / "model_tuning"
TREE_KNN_OUTPUT_DIR = MODEL_TUNING_DIR / "tree_knn"
SVM_NB_OUTPUT_DIR = MODEL_TUNING_DIR / "svm_naive_bayes"
ENSEMBLE_OUTPUT_DIR = MODEL_TUNING_DIR / "ensembles"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
TARGET_COLUMN = "y"
POSITIVE_LABEL = "yes"
