"""Train and compare antibiotic-resistance classifiers."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PACKAGES = ROOT / ".venv" / "Lib" / "site-packages"
if VENV_PACKAGES.exists():
    sys.path.insert(0, str(VENV_PACKAGES))

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from ml_features import (
    CATEGORICAL_FEATURES,
    DRUG_FEATURES,
    INTERACTION_FEATURES,
    MODEL_FEATURES,
    SEQUENCE_FEATURES,
)


DATA_FILE = ROOT / "data" / "audit" / "cleaned_candidate.csv"
SOURCE_DATA_FILE = ROOT / "data" / "balanced_dataset.xlsx"
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_FILE = ARTIFACT_DIR / "resistance_model.joblib"
METRICS_FILE = ARTIFACT_DIR / "metrics.json"
CATALOG_FILE = ARTIFACT_DIR / "antibiotics.json"


def make_preprocessor() -> ColumnTransformer:
    numeric = SEQUENCE_FEATURES + DRUG_FEATURES + INTERACTION_FEATURES
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def model_candidates() -> dict[str, object]:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=160, learning_rate=0.05, max_depth=3, random_state=42
        ),
        "Support Vector Machine": SVC(
            kernel="rbf",
            probability=True,
            random_state=42,
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=9, weights="distance"
        ),
        "Gaussian Naive Bayes": GaussianNB(),
    }


def evaluate(model: Pipeline, x_data: pd.DataFrame, y_data: pd.Series) -> dict:
    prediction = model.predict(x_data)
    probability = model.predict_proba(x_data)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_data, prediction, labels=[0, 1]).ravel()
    return {
        "rows": int(len(y_data)),
        "class_0": int((y_data == 0).sum()),
        "class_1": int((y_data == 1).sum()),
        "accuracy": round(float(accuracy_score(y_data, prediction)), 4),
        "balanced_accuracy": round(
            float(balanced_accuracy_score(y_data, prediction)), 4
        ),
        "precision": round(float(precision_score(y_data, prediction, zero_division=0)), 4),
        "recall": round(float(recall_score(y_data, prediction, zero_division=0)), 4),
        "f1": round(float(f1_score(y_data, prediction, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_data, probability)), 4),
        "mcc": round(float(matthews_corrcoef(y_data, prediction)), 4),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def antibiotic_catalog(df: pd.DataFrame) -> list[dict]:
    fields = DRUG_FEATURES + CATEGORICAL_FEATURES + [
        "chemical_formula",
        "side_effects",
        "resistance",
        "SMILES",
    ]
    catalog = []
    for name, group in df.groupby("antibiotic_id", sort=True):
        row = group.iloc[0]
        item = {}
        for field in fields:
            value = row[field]
            if pd.isna(value):
                value = "" if field not in DRUG_FEATURES else 0.0
            if isinstance(value, (np.integer, np.floating)):
                value = value.item()
            item[field] = value
        item["name"] = str(name)
        item["sample_count"] = int(len(group))
        catalog.append(item)
    return catalog


def main() -> None:
    ARTIFACT_DIR.mkdir(exist_ok=True)
    source_df = pd.read_excel(SOURCE_DATA_FILE)
    df = pd.read_csv(DATA_FILE)

    x = df[MODEL_FEATURES]
    y = df["label"].astype(int)
    groups = df["bacteria_seq"].astype(str)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.22, random_state=42)
    train_index, test_index = next(splitter.split(x, y, groups))
    x_train, x_test = x.iloc[train_index], x.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    rng = np.random.default_rng(42)
    train_class_counts = y_train.value_counts()
    majority_count = int(train_class_counts.max())
    balanced_indices = []
    for label, count in train_class_counts.items():
        label_indices = np.flatnonzero(y_train.to_numpy() == label)
        balanced_indices.extend(label_indices.tolist())
        if count < majority_count:
            balanced_indices.extend(
                rng.choice(
                    label_indices,
                    size=majority_count - int(count),
                    replace=True,
                ).tolist()
            )
    balanced_indices = np.asarray(balanced_indices)
    rng.shuffle(balanced_indices)
    x_train_balanced = x_train.iloc[balanced_indices]
    y_train_balanced = y_train.iloc[balanced_indices]

    comparisons = []
    fitted = {}
    for name, estimator in model_candidates().items():
        print(f"Training {name}...")
        pipeline = Pipeline(
            [("preprocessor", make_preprocessor()), ("classifier", estimator)]
        )
        pipeline.fit(x_train_balanced, y_train_balanced)
        train_scores = evaluate(pipeline, x_train, y_train)
        test_scores = evaluate(pipeline, x_test, y_test)
        comparisons.append(
            {
                "name": name,
                "family": "Classical ML",
                "train": train_scores,
                "test": test_scores,
                **{
                    key: test_scores[key]
                    for key in [
                        "accuracy",
                        "balanced_accuracy",
                        "precision",
                        "recall",
                        "f1",
                        "roc_auc",
                        "mcc",
                    ]
                },
            }
        )
        fitted[name] = pipeline
        print(
            f"  Train F1={train_scores['f1']:.4f} "
            f"Test F1={test_scores['f1']:.4f} "
            f"Test ROC-AUC={test_scores['roc_auc']:.4f}"
        )

    comparisons.sort(
        key=lambda item: (
            item["balanced_accuracy"],
            item["mcc"],
            item["roc_auc"],
        ),
        reverse=True,
    )
    best_name = comparisons[0]["name"]
    best_model = fitted[best_name]
    joblib.dump(best_model, MODEL_FILE)

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset": DATA_FILE.name,
        "feature_space": "Biological, chemical, interaction, and categorical descriptors",
        "feature_count": int(len(MODEL_FEATURES)),
        "classical_model_count": int(len(comparisons)),
        "deep_learning_model_count": 0,
        "best_model": best_name,
        "deployed_model": best_name,
        "selection_strategy": "Highest test balanced accuracy, then MCC and ROC-AUC",
        "source_rows": int(len(source_df)),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(train_index)),
        "test_rows": int(len(test_index)),
        "unique_sequences": int(df["bacteria_seq"].nunique()),
        "antibiotics": int(df["antibiotic_id"].nunique()),
        "split_strategy": "GroupShuffleSplit by protein sequence",
        "balancing_strategy": "Random minority oversampling on training partition only",
        "training_rows_before_balancing": int(len(y_train)),
        "training_rows_after_balancing": int(len(y_train_balanced)),
        "balanced_training_class_counts": {
            "susceptible": int((y_train_balanced == 0).sum()),
            "resistant": int((y_train_balanced == 1).sum()),
        },
        "train_class_counts": {
            "susceptible": int((y_train == 0).sum()),
            "resistant": int((y_train == 1).sum()),
        },
        "test_class_counts": {
            "susceptible": int((y_test == 0).sum()),
            "resistant": int((y_test == 1).sum()),
        },
        "models": comparisons,
    }
    METRICS_FILE.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    CATALOG_FILE.write_text(
        json.dumps(antibiotic_catalog(df), indent=2), encoding="utf-8"
    )
    print(f"Saved best model ({best_name}) to {MODEL_FILE}")


if __name__ == "__main__":
    main()
