import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = [
    "ear",
    "mar",
    "pitch",
    "yaw",
    "roll",
    "ear_mean_5s",
    "ear_std_5s",
    "abs_yaw_mean_5s",
]
TARGET_COLUMN = "label"
LABEL_NAMES = {
    0: "Attentive",
    1: "Distracted",
    2: "Sleeping / Drowsy",
}


def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    csv_path = os.path.join(project_root, "data", "training_data.csv")
    model_path = os.path.join(os.path.dirname(__file__), "attention_model.joblib")
    reports_dir = os.path.join(project_root, "reports")
    os.makedirs(reports_dir, exist_ok=True)

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at '{csv_path}'. Run record_data.py first.")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model not found at '{model_path}'. Run train_model.py first.")

    df = pd.read_csv(csv_path).dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
    bundle = joblib.load(model_path)
    model = bundle["model"] if isinstance(bundle, dict) and "model" in bundle else bundle
    cols = bundle.get("feature_columns", FEATURE_COLUMNS) if isinstance(bundle, dict) else FEATURE_COLUMNS

    X = df[cols]
    y = df[TARGET_COLUMN].astype(int)
    stratify_arg = y if y.value_counts().min() >= 2 else None

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_arg
    )

    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred).tolist()
    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=[LABEL_NAMES.get(c, str(c)) for c in sorted(y.unique())],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_test,
        y_pred,
        target_names=[LABEL_NAMES.get(c, str(c)) for c in sorted(y.unique())],
        digits=3,
        zero_division=0,
    )

    importances = {}
    if hasattr(model, "feature_importances_"):
        pairs = sorted(
            zip(cols, model.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
        importances = {feat: round(float(score), 4) for feat, score in pairs}

    summary = {
        "total_rows": int(len(df)),
        "test_samples": int(len(y_test)),
        "test_accuracy": round(acc, 4),
        "confusion_matrix": cm,
        "feature_importances": importances,
        "classification_report": report_dict,
    }

    json_out = os.path.join(reports_dir, "model_evaluation.json")
    txt_out = os.path.join(reports_dir, "model_evaluation.txt")

    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    lines = [
        "LearnSense Model Evaluation Report",
        f"Total Labeled Rows: {len(df)}",
        f"Test Split Samples: {len(y_test)}",
        f"Test Accuracy: {acc * 100:.2f}%",
        "",
        "Confusion Matrix (rows=actual, cols=predicted):",
        str(np.array(cm)),
        "",
        "Classification Report:",
        report_text,
        "Feature Importances (descending):",
    ]
    for feat, imp in importances.items():
        lines.append(f"  - {feat}: {imp:.4f}")

    with open(txt_out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\nSaved JSON report to: {json_out}")
    print(f"Saved text report to: {txt_out}")


if __name__ == "__main__":
    main()