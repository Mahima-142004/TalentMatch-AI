
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.feature_engineering import (
    build_feature_dataframe,
    fit_similarity_vectorizer,
    safe_text
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

DATASET_PATH = DATA_DIR / "train_cleaned.parquet"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
FEATURE_PATH = DATA_DIR / "train_features.parquet"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20


def load_training_data():
    """Load cleaned records and target labels."""

    print("\nLoading cleaned training dataset...")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATASET_PATH}"
        )

    dataframe = pd.read_parquet(DATASET_PATH)

    required_columns = [
        "clean_resume",
        "clean_jd",
        "label"
    ]

    for column in required_columns:
        if column not in dataframe.columns:
            raise ValueError(
                f"Required column '{column}' is missing."
            )

    dataframe = dataframe.copy()

    dataframe["clean_resume"] = (
        dataframe["clean_resume"].apply(safe_text)
    )

    dataframe["clean_jd"] = (
        dataframe["clean_jd"].apply(safe_text)
    )

    dataframe = dataframe.dropna(subset=["label"])

    print("Total records:", len(dataframe))

    print("\nClass distribution:")
    print(dataframe["label"].value_counts())

    return dataframe


def create_models():
    """Create the three models for comparison."""

    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            ))
        ]),

        "Linear SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LinearSVC(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                max_iter=5000
            ))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }


def evaluate_model(
    name,
    model,
    X_train,
    X_val,
    y_train,
    y_val
):
    """Train one model and evaluate it on validation data."""

    print("\n" + "=" * 55)
    print("TRAINING:", name)
    print("=" * 55)

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_val,
        predictions,
        average="weighted",
        zero_division=0
    )

    balanced_accuracy = balanced_accuracy_score(
        y_val,
        predictions
    )

    report = classification_report(
        y_val,
        predictions,
        zero_division=0
    )

    print("\nAccuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Weighted F1:", round(weighted_f1, 4))
    print("Balanced Accuracy:", round(balanced_accuracy, 4))

    print("\nClassification Report:")
    print(report)

    result = {
        "model": name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_accuracy": balanced_accuracy
    }

    return predictions, result, report


def save_confusion_matrix(name, y_true, predictions):
    """Save a validation confusion matrix."""

    labels = sorted(y_true.unique())

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=labels
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=labels
    )

    figure, axis = plt.subplots(figsize=(8, 6))

    display.plot(
        ax=axis,
        cmap="Blues",
        xticks_rotation=30,
        colorbar=False
    )

    axis.set_title(
        f"{name} - Corrected Validation Confusion Matrix"
    )

    figure.tight_layout()

    safe_name = (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    output_path = (
        REPORT_DIR
        / "figures"
        / f"{safe_name}_corrected_confusion_matrix.png"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    figure.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(figure)

    print("Confusion matrix saved:", output_path)


def main():

    print("\n======================================")
    print(" TALENTMATCH AI - CORRECTED TRAINING")
    print("======================================")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------
    # STEP 1: Load raw cleaned training records
    # -------------------------------------------------

    dataframe = load_training_data()

    X_raw = dataframe[
        ["clean_resume", "clean_jd"]
    ].copy()

    y = dataframe["label"].copy()

    # -------------------------------------------------
    # STEP 2: Split BEFORE fitting TF-IDF
    # -------------------------------------------------

    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_raw,
        y,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\n========== DATA SPLIT ==========")

    print("Training records:", len(X_train_raw))
    print("Validation records:", len(X_val_raw))

    print("\nTraining class distribution:")
    print(y_train.value_counts())

    print("\nValidation class distribution:")
    print(y_val.value_counts())

    # -------------------------------------------------
    # STEP 3: Fit TF-IDF ONLY on training split
    # -------------------------------------------------

    print("\n========== FITTING TRAINING VECTORIZER ==========")

    vectorizer = fit_similarity_vectorizer(
        X_train_raw["clean_resume"].tolist(),
        X_train_raw["clean_jd"].tolist()
    )

    if vectorizer is None:
        raise ValueError(
            "TF-IDF could not be fitted. "
            "Check the training text data."
        )

    print("TF-IDF vocabulary size:", len(vectorizer.vocabulary_))

    # -------------------------------------------------
    # STEP 4: Build training and validation features
    # -------------------------------------------------

    print("\n========== BUILDING TRAINING FEATURES ==========")

    X_train = build_feature_dataframe(
        X_train_raw,
        vectorizer=vectorizer
    )

    print("\n========== BUILDING VALIDATION FEATURES ==========")

    X_val = build_feature_dataframe(
        X_val_raw,
        vectorizer=vectorizer
    )

    if list(X_train.columns) != list(X_val.columns):
        raise ValueError(
            "Training and validation feature columns do not match."
        )

    print("\nNumber of features:", len(X_train.columns))

    # -------------------------------------------------
    # STEP 5: Train and compare three ML models
    # -------------------------------------------------

    models = create_models()

    results = []
    trained_models = {}

    for name, model in models.items():

        predictions, result, report = evaluate_model(
            name,
            model,
            X_train,
            X_val,
            y_train,
            y_val
        )

        trained_models[name] = model
        results.append(result)

        save_confusion_matrix(
            name,
            y_val,
            predictions
        )

        safe_name = (
            name.lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        report_path = (
            REPORT_DIR
            / f"{safe_name}_corrected_classification_report.txt"
        )

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as file:
            file.write(report)

    # -------------------------------------------------
    # STEP 6: Compare models using Macro F1
    # -------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="macro_f1",
        ascending=False
    )

    comparison_path = (
        REPORT_DIR / "corrected_model_comparison.csv"
    )

    results_df.to_csv(
        comparison_path,
        index=False
    )

    print("\n========== CORRECTED MODEL COMPARISON ==========")

    print(
        results_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    best_model_name = results_df.iloc[0]["model"]

    best_validation_score = float(
        results_df.iloc[0]["macro_f1"]
    )

    print("\nSelected model:", best_model_name)
    print("Validation Macro F1:", round(best_validation_score, 4))

    # -------------------------------------------------
    # STEP 7: Refit vectorizer on ALL training records
    # -------------------------------------------------

    print("\n========== FINAL MODEL REFITTING ==========")

    all_resumes = X_raw["clean_resume"].tolist()
    all_jds = X_raw["clean_jd"].tolist()

    final_vectorizer = fit_similarity_vectorizer(
        all_resumes,
        all_jds
    )

    if final_vectorizer is None:
        raise ValueError(
            "Final TF-IDF vectorizer could not be fitted."
        )

    # Build full training features using final vectorizer.
    X_all = build_feature_dataframe(
        X_raw,
        vectorizer=final_vectorizer
    )

    # Save full training features for reproducibility.
    X_all.to_parquet(
        FEATURE_PATH,
        index=False
    )

    # Recreate and fit the selected model on all training data.
    final_model = clone(create_models()[best_model_name])

    final_model.fit(X_all, y)

    # -------------------------------------------------
    # STEP 8: Save model and vectorizer together
    # -------------------------------------------------

    model_bundle = {
        "model": final_model,
        "vectorizer": final_vectorizer,
        "feature_columns": list(X_all.columns),
        "classes": list(final_model.classes_),
        "model_name": best_model_name,
        "validation_macro_f1": best_validation_score,
        "random_state": RANDOM_STATE,
        "validation_size": VALIDATION_SIZE
    }

    joblib.dump(
        model_bundle,
        MODEL_PATH
    )

    joblib.dump(
        final_vectorizer,
        VECTORIZER_PATH
    )

    print("\n========== SAVED FINAL MODEL ==========")

    print("Selected model:", best_model_name)
    print("Validation Macro F1:", round(best_validation_score, 4))
    print("Final training records:", len(X_all))
    print("Feature count:", len(X_all.columns))
    print("Model bundle:", MODEL_PATH)
    print("Vectorizer:", VECTORIZER_PATH)
    print("Training features:", FEATURE_PATH)
    print("Comparison report:", comparison_path)

    print("\nCorrected model training completed successfully!")


if __name__ == "__main__":
    main()
