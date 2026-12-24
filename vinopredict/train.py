"""Leakage-safe training and evaluation for VinoPredict.

Run: python -m vinopredict.train --data WineQT.csv --output artifacts/model.joblib
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .schema import FEATURES, LABELS, SCHEMA_VERSION

SEED = 42


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series, dict]:
    raw = pd.read_csv(path, sep=None, engine="python")
    raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]
    if raw.columns.duplicated().any():
        raise ValueError("Duplicate column names after normalization.")
    required = [*FEATURES, "quality"]
    missing = set(required) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    frame = raw.loc[:, required].apply(pd.to_numeric, errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    if frame.empty:
        raise ValueError("No rows with complete numeric features and quality labels.")
    q = frame["quality"]
    if not ((q.between(0, 10)) & (q == q.round())).all():
        raise ValueError("Quality must contain integer ratings between 0 and 10.")
    frame = frame.assign(quality=np.select([q <= 4, q <= 6], ["low", "middle"], default="high"))

    # Remove duplicates before splitting, ignoring ID. Drop conflicting labels
    # for identical features instead of allowing the same input in both sets.
    rows_after_cleaning = len(frame)
    frame = frame.drop_duplicates(subset=required)
    label_counts = frame.groupby(list(FEATURES), dropna=False)["quality"].transform("nunique")
    frame = frame.loc[label_counts == 1].reset_index(drop=True)

    x = frame.loc[:, list(FEATURES)]
    y = frame["quality"]
    if set(y.unique()) != set(LABELS) or y.value_counts().min() < 5:
        raise ValueError("Need at least five distinct samples per quality group (low, middle, high).")
    if (x < 0).any().any() or (x["density"] <= 0).any() or (x["ph"] > 14).any() or (x["alcohol"] > 100).any():
        raise ValueError("Feature values outside the supported chemical measurement ranges.")
    stats = {
        "input_rows": len(raw),
        "rows_after_numeric_cleaning": rows_after_cleaning,
        "retained_rows": len(frame),
        "class_counts": {str(k): int(v) for k, v in y.value_counts().items()},
    }
    return x, y, stats


def make_candidates() -> dict:
    # Class weights are learned from each training fold. This deliberately
    # replaces the old pre-split SMOTE oversampling; no synthetic holdout rows.
    return {
        "random_forest": (
            RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=1),
            {"classifier__n_estimators": [100, 200], "classifier__max_depth": [None, 10]},
        ),
        "svm": (
            SVC(class_weight="balanced", probability=True, random_state=SEED),
            {"classifier__C": [0.5, 2.0]},
        ),
        "logistic_regression": (
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
            {"classifier__C": [0.5, 2.0]},
        ),
        "decision_tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
            {"classifier__max_depth": [5, 10]},
        ),
    }


def train(data_path: Path, output_path: Path, *, quick: bool = False) -> dict:
    x, y, data_stats = load_data(data_path)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=SEED
    )
    if set(y_train) != set(LABELS) or set(y_test) != set(LABELS):
        raise ValueError("Training and holdout sets must each contain every quality group.")
    folds = min(5, int(y_train.value_counts().min()))
    if folds < 2:
        raise ValueError("Insufficient training samples for stratified cross-validation.")
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)

    scores = {}
    fitted = {}
    for name, (estimator, grid) in make_candidates().items():
        # Scaling occurs inside CV, fitted only on each training fold.
        pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", estimator)])
        if quick:
            grid = {key: [values[0]] for key, values in grid.items()}
        search = GridSearchCV(pipeline, grid, scoring="f1_macro", cv=cv, n_jobs=1, error_score="raise")
        search.fit(x_train, y_train)
        fitted[name] = search.best_estimator_
        scores[name] = {
            "cv_macro_f1": float(search.best_score_),
            "parameters": search.best_params_,
        }

    # Model selection is based entirely on training CV. Evaluate the selected
    # model once on untouched original holdout observations.
    best_name = max(scores, key=lambda name: scores[name]["cv_macro_f1"])
    model = fitted[best_name]
    predictions = model.predict(x_test)
    report = {
        "data": data_stats,
        "seed": SEED,
        "training_rows": len(x_train),
        "holdout_rows": len(x_test),
        "cv_folds": folds,
        "selection_metric": "macro_f1",
        "training_cv_candidates": scores,
        "selected_model": best_name,
        "holdout": {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
            "classification_report": classification_report(
                y_test, predictions, labels=list(LABELS), output_dict=True, zero_division=0
            ),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "features": list(FEATURES),
        "labels": list(LABELS),
        "model_name": best_name,
        "pipeline": model,
    }
    joblib.dump(artifact, output_path)
    output_path.with_suffix(".metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Original WineQT CSV (or same columns).")
    parser.add_argument("--output", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--quick", action="store_true", help="Use a reduced parameter grid for smoke tests.")
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.output, quick=args.quick), indent=2))


if __name__ == "__main__":
    main()
