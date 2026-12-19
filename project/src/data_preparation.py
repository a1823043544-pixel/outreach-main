"""Validate, split and transform the bank marketing data."""

import numpy as np
import pandas as pd
import argparse
import hashlib
import io
import json
import platform
import urllib.request
import zipfile
import joblib
import sklearn
from datetime import datetime, timezone
from pathlib import Path
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from settings import (
    MODEL_SAVE_DIR,
    OUTPUT_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)


NUMERIC_COLUMNS = ["age", "balance", "day", "campaign", "pdays", "previous"]
CATEGORICAL_COLUMNS = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
]
EXPECTED_COLUMNS = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "balance",
    "housing",
    "loan",
    "contact",
    "day",
    "month",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "y",
]
ALLOWED_CATEGORIES = {
    "job": {
        "admin.",
        "unknown",
        "unemployed",
        "management",
        "housemaid",
        "entrepreneur",
        "student",
        "blue-collar",
        "self-employed",
        "retired",
        "technician",
        "services",
    },
    "marital": {"married", "divorced", "single"},
    "education": {"unknown", "secondary", "primary", "tertiary"},
    "default": {"yes", "no"},
    "housing": {"yes", "no"},
    "loan": {"yes", "no"},
    "contact": {"unknown", "telephone", "cellular"},
    "month": {
        "jan",
        "feb",
        "mar",
        "apr",
        "may",
        "jun",
        "jul",
        "aug",
        "sep",
        "oct",
        "nov",
        "dec",
    },
    "poutcome": {"unknown", "other", "failure", "success"},
}


def validate_and_clean(df):
    """Validate the schema and drop exact duplicates while preserving the first row ID."""
    missing, extra = (
        set(EXPECTED_COLUMNS) - set(df.columns),
        set(df.columns) - set(EXPECTED_COLUMNS),
    )
    if missing or extra:
        raise ValueError(
            f"Expected bank-full.csv schema. Missing={sorted(missing)}, extra={sorted(extra)}"
        )
    out = df.loc[:, EXPECTED_COLUMNS].copy()
    for col in CATEGORICAL_COLUMNS + ["y"]:
        out[col] = (
            out[col]
            .map(lambda v: v.strip().lower() if isinstance(v, str) else v)
            .replace("", np.nan)
        )
    if out["y"].isna().any() or not set(out["y"].unique()).issubset({"yes", "no"}):
        raise ValueError("Target must contain only non-missing yes/no.")
    for col in NUMERIC_COLUMNS + ["duration"]:
        out[col] = pd.to_numeric(out[col], errors="raise")
        observed = out[col].dropna()
        if np.isinf(observed).any() or not np.equal(observed, np.floor(observed)).all():
            raise ValueError(f"Invalid integer values in {col}")
    checks = {
        "age": out.age.between(1, 120),
        "day": out.day.between(1, 31),
        "campaign": out.campaign.ge(1),
        "pdays": out.pdays.ge(-1),
        "previous": out.previous.ge(0),
        "duration": out.duration.ge(0),
    }
    for col, good in checks.items():
        if ((~good) & out[col].notna()).any():
            raise ValueError(f"Out-of-domain values in {col}")
    for col, allowed in ALLOWED_CATEGORIES.items():
        invalid = set(out[col].dropna().unique()) - allowed
        if invalid:
            raise ValueError(f"Unexpected raw categories in {col}: {sorted(invalid)}")
    duplicates = int(out.duplicated().sum())
    return out.loc[~out.duplicated()].copy(), duplicates


class BankFeatureBuilder(BaseEstimator, TransformerMixin):
    """Drop call duration and encode prior contact separately from elapsed days."""

    def fit(self, X, y=None):
        required = set(NUMERIC_COLUMNS + CATEGORICAL_COLUMNS)
        if required - set(X.columns):
            raise ValueError(f"Missing input fields: {sorted(required - set(X.columns))}")
        self.feature_names_in_ = np.array(X.columns, dtype=object)
        self.n_features_in_ = len(X.columns)
        return self

    def transform(self, X):
        out = X.loc[:, NUMERIC_COLUMNS + CATEGORICAL_COLUMNS].copy()
        for col in CATEGORICAL_COLUMNS:
            out[col] = (
                out[col]
                .map(lambda v: v.strip().lower() if isinstance(v, str) else v)
                .replace("", np.nan)
            )
        for col in NUMERIC_COLUMNS:
            out[col] = pd.to_numeric(out[col], errors="raise")
        out["previously_contacted"] = np.where(
            out.pdays.isna(), np.nan, (out.pdays >= 0).astype(float)
        )
        out.loc[out.pdays.eq(-1), "pdays"] = np.nan
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(
            NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + ["previously_contacted"],
            dtype=object,
        )


def build_preprocessor():
    """Return an unfitted pipeline that produces dense float64 features.

    Preserve the explicit unknown category and encode genuine categorical blanks as missing.
    """
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="constant", fill_value="missing", keep_empty_features=True),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64),
            ),
        ]
    )
    columns = ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_COLUMNS + ["previously_contacted"]),
            ("categorical", categorical, CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("features", BankFeatureBuilder()), ("columns", columns)])


TEST_SIZE = 0.20
DATA_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
SOURCE_URL = "https://archive.ics.uci.edu/dataset/222/bank+marketing"
EXPECTED_RAW_SHA256 = "d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8", newline="\r\n"
    )


def download_data(overwrite=False):
    """Download and verify the source dataset, preserving an existing file by default."""
    path = Path(RAW_DATA_PATH)
    if path.exists() and not overwrite:
        return path
    req = urllib.request.Request(DATA_URL, headers={"User-Agent": "AIT201-Data-Acquisition/1.0"})
    with urllib.request.urlopen(req, timeout=60) as response:
        archive = response.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as outer:
        with zipfile.ZipFile(io.BytesIO(outer.read("bank.zip"))) as inner:
            csv, names = inner.read("bank-full.csv"), inner.read("bank-names.txt")
    if hashlib.sha256(csv).hexdigest() != EXPECTED_RAW_SHA256:
        raise ValueError(
            "Official file differs from the reviewed version; review before proceeding."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(csv)
    (path.parent / "bank-names.txt").write_bytes(names)
    write_json(
        path.parent / "download_provenance.json",
        {
            "url": DATA_URL,
            "source": SOURCE_URL,
            "downloaded_utc": datetime.now(timezone.utc).isoformat(),
            "archive_sha256": hashlib.sha256(archive).hexdigest(),
            "csv_sha256": sha256(path),
        },
    )
    return path


def load_raw_data():
    path = Path(RAW_DATA_PATH)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run: python -m src.data_preparation --download")
    if sha256(path) != EXPECTED_RAW_SHA256:
        raise ValueError(
            "Raw CSV does not match the reviewed UCI snapshot. Restore it or review the dataset version first."
        )
    df = pd.read_csv(path, sep=";", keep_default_na=False, na_values=[""])
    df.index = pd.Index(range(1, len(df) + 1), name="source_row_id")
    return df


def prepare_data():
    """Fit preprocessing on the training split and save raw and encoded splits."""
    raw = load_raw_data()
    clean, duplicates = validate_and_clean(raw)
    train, test = train_test_split(
        clean,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=clean[TARGET_COLUMN],
    )
    y_train, y_test = train[TARGET_COLUMN].copy(), test[TARGET_COLUMN].copy()
    pipeline = build_preprocessor()
    pipeline.fit(train.drop(columns=TARGET_COLUMN), y_train)
    names = pipeline.get_feature_names_out().tolist()
    X_train = pd.DataFrame(
        pipeline.transform(train.drop(columns=TARGET_COLUMN)),
        index=train.index,
        columns=names,
    )
    X_test = pd.DataFrame(
        pipeline.transform(test.drop(columns=TARGET_COLUMN)),
        index=test.index,
        columns=names,
    )
    if not (np.isfinite(X_train.to_numpy()).all() and np.isfinite(X_test.to_numpy()).all()):
        raise ValueError("Non-finite transformed features")
    if any("duration" in x for x in names) or TARGET_COLUMN in names:
        raise AssertionError("Post-call duration or target entered predictors")
    processed = Path(PROCESSED_DIR)
    processed.mkdir(parents=True, exist_ok=True)
    # Keep saved split hashes identical to the distributed Windows snapshot.
    train.to_csv(TRAIN_DATA_PATH, index=True, lineterminator="\r\n")
    test.to_csv(TEST_DATA_PATH, index=True, lineterminator="\r\n")
    for name, obj in [
        ("X_train", X_train),
        ("X_test", X_test),
        ("y_train", y_train),
        ("y_test", y_test),
    ]:
        obj.to_csv(processed / f"{name}.csv", index=True, lineterminator="\r\n")
    pd.DataFrame(
        {
            "source_row_id": clean.index,
            "split": np.where(clean.index.isin(train.index), "train", "test"),
        }
    ).to_csv(processed / "split_manifest.csv", index=False, lineterminator="\r\n")
    joblib.dump(pipeline, Path(MODEL_SAVE_DIR) / "preprocessor.joblib")
    write_json(processed / "feature_names.json", names)
    audit_dir = Path(OUTPUT_DIR) / "preprocessing"
    audit_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "column": EXPECTED_COLUMNS,
            "dtype": [str(raw[c].dtype) for c in EXPECTED_COLUMNS],
            "blank_or_null": [int(raw[c].isna().sum()) for c in EXPECTED_COLUMNS],
            "unknown_count": [int(raw[c].eq("unknown").sum()) for c in EXPECTED_COLUMNS],
            "unique_values": [int(raw[c].nunique()) for c in EXPECTED_COLUMNS],
        }
    ).to_csv(audit_dir / "data_quality.csv", index=False)
    raw.select_dtypes(include="number").describe().T.to_csv(audit_dir / "raw_numeric_summary.csv")
    feature_map = []
    for feature in names:
        source = (
            feature
            if feature
            in [
                "age",
                "balance",
                "day",
                "campaign",
                "pdays",
                "previous",
                "previously_contacted",
            ]
            else next(c for c in CATEGORICAL_COLUMNS if feature.startswith(c + "_"))
        )
        feature_map.append(
            {
                "output_feature": feature,
                "source_field": source,
                "transform": (
                    "train-median + StandardScaler"
                    if source not in CATEGORICAL_COLUMNS
                    else "explicit unknown + one-hot"
                ),
            }
        )
    pd.DataFrame(feature_map).to_csv(audit_dir / "feature_dictionary.csv", index=False)
    stats = {}
    for name, frame in [("cleaned", clean), ("train", train), ("test", test)]:
        yes = int(frame[TARGET_COLUMN].eq("yes").sum())
        stats[name] = {
            "rows": len(frame),
            "yes": yes,
            "no": len(frame) - yes,
            "yes_rate": yes / len(frame),
        }
    metadata = {
        "dataset": "UCI Bank Marketing / legacy bank-full.csv",
        "source_url": SOURCE_URL,
        "raw_sha256": sha256(RAW_DATA_PATH),
        "matches_reviewed_uci_file": sha256(RAW_DATA_PATH) == EXPECTED_RAW_SHA256,
        "raw_rows": len(raw),
        "raw_columns": len(raw.columns),
        "exact_duplicates_removed": duplicates,
        "missing_cells": int(raw.isna().sum().sum()),
        "seed": RANDOM_SEED,
        "test_size": TEST_SIZE,
        "split_method": "stratified random; retrospective comparison, not future-time validation",
        "labels": {"positive": "yes", "negative": "no"},
        "statistics": stats,
        "input_columns": [c for c in EXPECTED_COLUMNS if c != TARGET_COLUMN],
        "excluded_predictors": ["duration"],
        "engineered_feature": "previously_contacted = (pdays >= 0)",
        "transformed_columns": len(names),
        "feature_names": names,
        "unknown_policy": "Retain explicit unknown; true categorical blanks -> missing token, train-fitted.",
        "pdays_policy": "-1 -> no previous contact flag plus train-median elapsed-day imputation.",
        "outliers": "Retain plausible negative balances and age/balance/campaign tails; no clipping.",
        "resampling": "None. Class weights/resampling belong inside training CV only.",
        "prediction_time": "Just before the recorded scheduled call; campaign ordinal, planned channel/date assumed known.",
        "limitations": [
            "No customer IDs: client overlap cannot be ruled out.",
            "Random split is not temporal validation.",
            "No macroeconomic fields in this version.",
        ],
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "artifact_sha256": {
            name: sha256(processed / name)
            for name in [
                "train.csv",
                "test.csv",
                "split_manifest.csv",
                "feature_names.json",
            ]
        },
    }
    write_json(processed / "metadata.json", metadata)
    return X_train, X_test, y_train, y_test


def load_raw_splits():
    """Verify the saved data and return the raw training and holdout splits."""
    if not Path(TRAIN_DATA_PATH).exists() or not Path(TEST_DATA_PATH).exists():
        prepare_data()
    metadata = json.loads((Path(PROCESSED_DIR) / "metadata.json").read_text(encoding="utf-8"))
    if metadata["raw_sha256"] != sha256(RAW_DATA_PATH):
        raise ValueError("Raw file changed: rerun preprocessing before EDA.")
    for path in [TRAIN_DATA_PATH, TEST_DATA_PATH]:
        if sha256(path) != metadata["artifact_sha256"][Path(path).name]:
            raise ValueError("Saved split was modified: rerun preprocessing.")
    return pd.read_csv(TRAIN_DATA_PATH, index_col="source_row_id"), pd.read_csv(
        TEST_DATA_PATH, index_col="source_row_id"
    )


if __name__ == "__main__":
    # Serialize the transformer under its importable module name even with -m.
    from src.data_preparation import prepare_data

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        download_data()
    a = prepare_data()
    print(f"Data preparation complete. Train {a[0].shape}; test {a[1].shape}; positive label=yes.")
