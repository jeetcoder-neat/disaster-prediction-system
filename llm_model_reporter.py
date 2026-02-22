"""
LLM-Powered ML Model Reporter
------------------------------

Trains a model on a tabular dataset and generates a structured
model performance report using an LLM (local or fallback).

Run:
    python llm_model_reporter.py
"""

import json
import subprocess
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score


def train_model():
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions)

    feature_importances = sorted(
        zip(data.feature_names, model.feature_importances_),
        key=lambda x: x[1],
        reverse=True
    )[:5]

    return {
        "accuracy": accuracy,
        "classification_report": report,
        "top_features": feature_importances,
    }


def generate_llm_report(metrics):
    prompt = f"""
You are a senior machine learning engineer.

Given the following model metrics:

Accuracy: {metrics['accuracy']}
Classification Report:
{metrics['classification_report']}

Top 5 Important Features:
{metrics['top_features']}

Generate a concise professional ML evaluation report including:
- Model strengths
- Weaknesses
- Overfitting risk
- Suggested improvements
"""

    try:
        # Requires Ollama installed with a model like mistral
        result = subprocess.run(
            ["ollama", "run", "mistral", prompt],
            capture_output=True,
            text=True
        )
        return result.stdout.strip()
    except Exception:
        return "LLM not available. Install Ollama for AI-generated insights."


if __name__ == "__main__":
    metrics = train_model()

    print("\n=== Raw Metrics ===\n")
    print(json.dumps(metrics, indent=2))

    print("\n=== AI-Generated Report ===\n")
    print(generate_llm_report(metrics))