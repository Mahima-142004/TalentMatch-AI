
"""
TalentMatch AI - Final Test Evaluation

Evaluates the saved trained model on the separate test dataset.
Uses the same TF-IDF vectorizer fitted during training.
"""

from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)

from src.feature_engineering import build_feature_dataframe


ROOT = Path(__file__).resolve().parent.parent

TEST_PATH = ROOT / "data" / "processed" / "test_cleaned.parquet"
MODEL_PATH = ROOT / "models" / "best_model.joblib"

REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("\n======================================")
    print(" TALENTMATCH AI - FINAL TEST EVALUATION")
    print("======================================")

    # 1. Load test dataset
    print("\nLoading test dataset...")

    if not TEST_PATH.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_PATH}"
        )

    test_df = pd.read_parquet(TEST_PATH)

    print(f"Test records: {len(test_df)}")

    print("\nActual class distribution:")
    print(test_df["label"].value_counts())

    # 2. Load trained model bundle
    print("\nLoading trained model bundle...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    vectorizer = bundle["vectorizer"]
    feature_columns = bundle["feature_columns"]

    print(f"Selected model: {bundle['model_name']}")
    print(
        f"Training validation Macro F1: "
        f"{bundle['validation_macro_f1']:.4f}"
    )

    # 3. Build test features using training vectorizer
    print("\nBuilding test features...")

    X_test = build_feature_dataframe(
        test_df,
        vectorizer=vectorizer
    )

    # Keep exactly the same feature order as training
    X_test = X_test.reindex(
        columns=feature_columns,
        fill_value=0
    )

    y_test = test_df["label"].astype(str)

    print(f"Test feature shape: {X_test.shape}")

    # 4. Generate predictions
    print("\nGenerating predictions...")

    predictions = model.predict(X_test)

    # 5. Calculate evaluation metrics
    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions
    )

    print("\n========== FINAL TEST RESULTS ==========")

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Macro F1:          {macro_f1:.4f}")
    print(f"Weighted F1:       {weighted_f1:.4f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.4f}")

    # 6. Classification report
    class_names = [
        "Good Fit",
        "No Fit",
        "Potential Fit"
    ]

    report = classification_report(
        y_test,
        predictions,
        labels=class_names,
        target_names=class_names,
        zero_division=0
    )

    print("\n========== CLASSIFICATION REPORT ==========")
    print(report)

    # 7. Confusion matrix
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=class_names
    )

    print("\n========== CONFUSION MATRIX ==========")
    print(matrix)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        xticks_rotation=20
    )

    ax.set_title("TalentMatch AI - Test Confusion Matrix")
    plt.tight_layout()

    figure_path = (
        FIGURE_DIR / "final_test_confusion_matrix.png"
    )

    plt.savefig(figure_path, dpi=300)
    plt.close()

    # 8. Majority-class baseline
    majority_label = y_test.value_counts().idxmax()

    baseline_predictions = [
        majority_label
    ] * len(y_test)

    baseline_accuracy = accuracy_score(
        y_test,
        baseline_predictions
    )

    baseline_macro_f1 = f1_score(
        y_test,
        baseline_predictions,
        average="macro",
        zero_division=0
    )

    print("\n========== BASELINE COMPARISON ==========")

    print(f"Majority baseline class: {majority_label}")
    print(f"Baseline accuracy:       {baseline_accuracy:.4f}")
    print(f"Model accuracy:          {accuracy:.4f}")
    print(
        f"Accuracy improvement:    "
        f"{accuracy - baseline_accuracy:+.4f}"
    )

    print(f"Baseline Macro F1:       {baseline_macro_f1:.4f}")
    print(f"Model Macro F1:          {macro_f1:.4f}")

    # 9. Save predictions
    results_df = test_df.copy()

    results_df["predicted_label"] = predictions
    results_df["correct_prediction"] = (
        results_df["label"] == results_df["predicted_label"]
    )

    predictions_path = (
        REPORT_DIR / "final_test_predictions.csv"
    )

    results_df.to_csv(
        predictions_path,
        index=False
    )

    # 10. Save evaluation report
    report_path = (
        REPORT_DIR / "final_test_evaluation.txt"
    )

    with open(report_path, "w", encoding="utf-8") as file:

        file.write("TALENTMATCH AI - FINAL TEST EVALUATION\n")
        file.write("=" * 50 + "\n\n")

        file.write(f"Test records: {len(test_df)}\n")
        file.write(f"Model: {bundle['model_name']}\n\n")

        file.write(f"Accuracy: {accuracy:.4f}\n")
        file.write(f"Macro F1: {macro_f1:.4f}\n")
        file.write(f"Weighted F1: {weighted_f1:.4f}\n")
        file.write(
            f"Balanced Accuracy: {balanced_accuracy:.4f}\n\n"
        )

        file.write("CLASSIFICATION REPORT\n")
        file.write(report + "\n")

        file.write("CONFUSION MATRIX\n")
        file.write(str(matrix) + "\n\n")

        file.write("BASELINE COMPARISON\n")
        file.write(f"Baseline class: {majority_label}\n")
        file.write(
            f"Baseline accuracy: {baseline_accuracy:.4f}\n"
        )
        file.write(
            f"Baseline Macro F1: {baseline_macro_f1:.4f}\n"
        )

    print("\n========== FILES SAVED ==========")
    print(f"Evaluation report: {report_path}")
    print(f"Predictions:       {predictions_path}")
    print(f"Confusion matrix:  {figure_path}")

    print("\nFinal test evaluation completed successfully!")


if __name__ == "__main__":
    main()
