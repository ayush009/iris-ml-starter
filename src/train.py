"""
Iris Classification — Mini Project
----------------------------------
Trains multiple models (LogReg, SVM, Decision Tree) on the Iris dataset and compares performance.
Saves:
- results/metrics.json
- results/confusion_matrix.png
- models/best_model.joblib
"""

import json
import os
from dataclasses import dataclass
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from joblib import dump

@dataclass
class ModelSpec:
    name: str
    pipeline: Pipeline

def load_data(test_size: float = 0.2, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    iris = datasets.load_iris()
    X = iris.data
    y = iris.target
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

def build_models() -> Dict[str, ModelSpec]:
    return {
        "LogisticRegression": ModelSpec(
            "LogisticRegression",
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])
        ),
        "SVM": ModelSpec(
            "SVM",
            Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", probability=True))])
        ),
        "DecisionTree": ModelSpec(
            "DecisionTree",
            Pipeline([("clf", DecisionTreeClassifier(random_state=42))])
        ),
    }

def evaluate(models: Dict[str, ModelSpec], X_train, X_test, y_train, y_test) -> Dict[str, Any]:
    results = {}
    for name, spec in models.items():
        model = spec.pipeline
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        results[name] = {
            "cv_mean_accuracy": float(np.mean(cv_scores)),
            "cv_std_accuracy": float(np.std(cv_scores)),
            "test_accuracy": float(acc),
            "classification_report": report,
        }
    return results

def plot_confusion_matrix(best_model: Pipeline, X_test, y_test, out_path: str) -> None:
    y_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    fig, ax = plt.subplots(figsize=(5, 4), dpi=150)
    disp.plot(ax=ax)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)

def main():
    # Paths
    results_dir = "results"
    models_dir = "models"
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    X_train, X_test, y_train, y_test = load_data()
    models = build_models()
    results = evaluate(models, X_train, X_test, y_train, y_test)

    # Pick best by test accuracy
    best_name = max(results.keys(), key=lambda k: results[k]["test_accuracy"])
    best_model = models[best_name].pipeline.fit(X_train, y_train)

    # Save artifacts
    with open(os.path.join(results_dir, "metrics.json"), "w") as f:
        json.dump({"results": results, "best_model": best_name}, f, indent=2)

    plot_confusion_matrix(best_model, X_test, y_test, os.path.join(results_dir, "confusion_matrix.png"))
    dump(best_model, os.path.join(models_dir, "best_model.joblib"))

    print(f"Best model: {best_name}")
    print(f"Test accuracy: {results[best_name]['test_accuracy']:.4f}")
    print("Artifacts saved to 'results/' and 'models/'.")

if __name__ == "__main__":
    main()