"""
Trains a groove/genre classifier on the synthetic dataset, tracking the
run in MLflow and registering the trained model.

Run: python train.py
Requires: generate_dataset.py has been run first (produces dataset.json)
Requires: an MLflow tracking server or local file store (defaults to
local ./mlruns directory if MLFLOW_TRACKING_URI isn't set).
"""

import json
import os
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.pipeline import Pipeline

from features import extract_features, feature_names

# Explicit, absolute tracking URI. MLflow's default is relative to the
# current working directory, which silently breaks the moment training
# is run from one directory and the API is served from another — both
# ends up pointing at DIFFERENT tracking stores with no error, just a
# missing model. Pinning this to a fixed absolute path (shared via the
# MLFLOW_TRACKING_URI env var, same value the API reads) is the fix.
DEFAULT_TRACKING_URI = "sqlite:///" + os.path.abspath(
    os.path.join(os.path.dirname(__file__), "mlflow.db")
)
mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))

EXPERIMENT_NAME = "groove-genre-classifier"
MODEL_NAME = "groove-classifier"


def load_dataset(path: str = "dataset.json"):
    with open(path) as f:
        data = json.load(f)
    X = np.array([extract_features(d["pattern"]) for d in data])
    y = np.array([d["label"] for d in data])
    return X, y


def train_and_log(
    n_estimators: int = 100,
    max_depth: int = 8,
    test_size: float = 0.2,
    random_state: int = 42,
):
    mlflow.set_experiment(EXPERIMENT_NAME)

    X, y = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    with mlflow.start_run() as run:
        # Log hyperparameters up front — this is what makes MLflow
        # experiment comparison useful later: every run's config is
        # searchable and comparable, not buried in a notebook.
        mlflow.log_params({
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "test_size": test_size,
            "random_state": random_state,
            "n_train_samples": len(X_train),
            "n_test_samples": len(X_test),
            "n_features": X.shape[1],
        })

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
            )),
        ])

        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="macro", zero_division=0
        )

        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision_macro": precision,
            "recall_macro": recall,
            "f1_macro": f1,
        })

        # Per-class metrics too — macro averages can hide a class the
        # model is quietly bad at. Worth surfacing explicitly rather
        # than trusting one aggregate number, which is a real mistake
        # that ships broken models in production.
        classes = sorted(set(y))
        per_class_precision, per_class_recall, per_class_f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average=None, labels=classes, zero_division=0
        )
        for cls, p, r, f in zip(classes, per_class_precision, per_class_recall, per_class_f1):
            mlflow.log_metrics({
                f"precision_{cls}": p,
                f"recall_{cls}": r,
                f"f1_{cls}": f,
            })

        cm = confusion_matrix(y_test, y_pred, labels=classes)
        cm_path = "confusion_matrix.json"
        with open(cm_path, "w") as f:
            json.dump({"labels": classes, "matrix": cm.tolist()}, f, indent=2)
        mlflow.log_artifact(cm_path)
        os.remove(cm_path)

        feat_names_path = "feature_names.json"
        with open(feat_names_path, "w") as f:
            json.dump(feature_names(), f, indent=2)
        mlflow.log_artifact(feat_names_path)
        os.remove(feat_names_path)

        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            registered_model_name=MODEL_NAME,
        )

        print(f"Run ID: {run.info.run_id}")
        print(f"Accuracy: {accuracy:.3f}")
        print(f"Macro F1: {f1:.3f}")
        print("\nPer-class F1:")
        for cls, f in zip(classes, per_class_f1):
            print(f"  {cls}: {f:.3f}")
        print("\nConfusion matrix (rows=true, cols=predicted):")
        print("Classes:", classes)
        print(cm)

        return run.info.run_id, accuracy


if __name__ == "__main__":
    train_and_log()
