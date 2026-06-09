"""Reproducible grouped-validation experiments for model improvement."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PACKAGES = ROOT / ".venv" / "Lib" / "site-packages"
if VENV_PACKAGES.exists():
    sys.path.insert(0, str(VENV_PACKAGES))

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_features import (
    CATEGORICAL_FEATURES,
    DRUG_FEATURES,
    INTERACTION_FEATURES,
    MODEL_FEATURES,
    SEQUENCE_FEATURES,
)


DATA_FILE = ROOT / "data" / "balanced_dataset.xlsx"
REPORT_FILE = ROOT / "artifacts" / "improvement_experiments.json"
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def add_amino_acid_composition(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    sequences = frame["bacteria_seq"].astype(str).str.upper()
    lengths = sequences.str.len().clip(lower=1)
    for amino_acid in AMINO_ACIDS:
        frame[f"aa_{amino_acid}"] = sequences.str.count(amino_acid) / lengths
    return frame


def make_preprocessor(features: list[str]) -> ColumnTransformer:
    numeric = [feature for feature in features if feature not in CATEGORICAL_FEATURES]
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


def candidates() -> dict[str, tuple[list[str], object]]:
    base_features = list(MODEL_FEATURES)
    composition_features = base_features + [
        f"aa_{amino_acid}" for amino_acid in AMINO_ACIDS
    ]
    return {
        "Baseline Logistic Regression": (
            base_features,
            LogisticRegression(
                max_iter=3000, class_weight="balanced", random_state=42
            ),
        ),
        "Composition Logistic Regression": (
            composition_features,
            LogisticRegression(
                C=0.25, max_iter=3000, class_weight="balanced", random_state=42
            ),
        ),
        "Shrinkage LDA": (
            composition_features,
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        ),
        "Regularized Extra Trees": (
            composition_features,
            ExtraTreesClassifier(
                n_estimators=500,
                max_depth=8,
                min_samples_leaf=5,
                max_features=0.7,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42,
            ),
        ),
        "Histogram Gradient Boosting": (
            composition_features,
            HistGradientBoostingClassifier(
                max_iter=250,
                learning_rate=0.04,
                max_leaf_nodes=15,
                l2_regularization=2,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    }


def fold_metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    prediction = probability >= 0.5
    return {
        "accuracy": accuracy_score(y_true, prediction),
        "balanced_accuracy": balanced_accuracy_score(y_true, prediction),
        "precision": precision_score(y_true, prediction, zero_division=0),
        "recall": recall_score(y_true, prediction, zero_division=0),
        "f1": f1_score(y_true, prediction, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probability),
        "mcc": matthews_corrcoef(y_true, prediction),
    }


def main() -> None:
    frame = pd.read_excel(DATA_FILE).drop_duplicates(
        ["bacteria_seq", "antibiotic_id", "label"]
    )
    frame = add_amino_acid_composition(frame).reset_index(drop=True)
    target = frame["label"].astype(int).to_numpy()
    groups = frame["bacteria_seq"].astype(str).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    results = []
    for name, (features, estimator) in candidates().items():
        folds = []
        print(f"Evaluating {name}...")
        for train_index, test_index in splitter.split(frame, target, groups):
            pipeline = Pipeline(
                [
                    ("preprocessor", make_preprocessor(features)),
                    ("classifier", estimator),
                ]
            )
            pipeline.fit(frame.iloc[train_index][features], target[train_index])
            probability = pipeline.predict_proba(frame.iloc[test_index][features])[:, 1]
            folds.append(fold_metrics(target[test_index], probability))

        summary = {}
        for metric in folds[0]:
            values = [fold[metric] for fold in folds]
            summary[metric] = {
                "mean": round(float(np.mean(values)), 4),
                "std": round(float(np.std(values)), 4),
            }
        results.append({"name": name, "folds": folds, "summary": summary})

    results.sort(
        key=lambda item: (
            item["summary"]["mcc"]["mean"],
            item["summary"]["f1"]["mean"],
        ),
        reverse=True,
    )
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": DATA_FILE.name,
        "rows": int(len(frame)),
        "validation": "5-fold StratifiedGroupKFold by protein sequence",
        "note": "Experimental models are not deployed unless they robustly beat the baseline.",
        "results": results,
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report to {REPORT_FILE}")


if __name__ == "__main__":
    main()
