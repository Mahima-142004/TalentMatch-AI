
"""
TalentMatch AI - Error Analysis

Identifies incorrect predictions, examines five examples,
and saves an error analysis report.
"""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

PREDICTIONS_PATH = ROOT / "reports" / "final_test_predictions.csv"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def describe_error(actual, predicted):

    descriptions = {
        ("Good Fit", "No Fit"):
            "False rejection: Good Fit classified as No Fit.",

        ("Good Fit", "Potential Fit"):
            "Underestimation: Good Fit classified as Potential Fit.",

        ("Potential Fit", "No Fit"):
            "Possible false rejection: Potential Fit classified as No Fit.",

        ("Potential Fit", "Good Fit"):
            "Overestimation: Potential Fit classified as Good Fit.",

        ("No Fit", "Good Fit"):
            "False acceptance: No Fit classified as Good Fit.",

        ("No Fit", "Potential Fit"):
            "Overestimation: No Fit classified as Potential Fit."
    }

    return descriptions.get(
        (actual, predicted),
        "Other classification error."
    )


def shorten_text(value, limit=700):

    if pd.isna(value):
        return ""

    text = " ".join(str(value).split())

    if len(text) > limit:
        return text[:limit] + "..."

    return text


def main():

    print("\n======================================")
    print(" TALENTMATCH AI - ERROR ANALYSIS")
    print("======================================")

    # 1. Load prediction results
    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {PREDICTIONS_PATH}"
        )

    df = pd.read_csv(PREDICTIONS_PATH)

    required_columns = {
        "resume",
        "jd",
        "label",
        "predicted_label"
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # 2. Identify incorrect predictions
    df["correct_prediction"] = (
        df["label"].astype(str)
        == df["predicted_label"].astype(str)
    )

    errors = df[~df["correct_prediction"]].copy()

    print(f"\nTotal test records: {len(df)}")
    print(f"Correct predictions: {len(df) - len(errors)}")
    print(f"Incorrect predictions: {len(errors)}")

    print(
        f"Error rate: {len(errors) / len(df) * 100:.2f}%"
    )

    # 3. Actual vs predicted error distribution
    print("\n========== ERROR DISTRIBUTION ==========")

    error_distribution = (
        errors.groupby(["label", "predicted_label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    print(error_distribution.to_string(index=False))

    error_distribution.to_csv(
        REPORT_DIR / "error_distribution.csv",
        index=False
    )

    # 4. Add error descriptions
    errors["error_type"] = errors.apply(
        lambda row: describe_error(
            str(row["label"]),
            str(row["predicted_label"])
        ),
        axis=1
    )

    # 5. Select five representative incorrect predictions
    selected_indices = []

    for _, group in errors.groupby(
        ["label", "predicted_label"],
        sort=False
    ):

        selected_indices.append(group.index[0])

        if len(selected_indices) >= 5:
            break

    # Fill remaining slots if needed
    if len(selected_indices) < 5:

        for index in errors.index:

            if index not in selected_indices:
                selected_indices.append(index)

            if len(selected_indices) >= 5:
                break

    examples = errors.loc[selected_indices].copy()

    # IMPORTANT FIX:
    # Add case_number to the examples DataFrame itself.
    examples = examples.reset_index(drop=True)
    examples["case_number"] = range(1, len(examples) + 1)

    # 6. Display and prepare examples
    output_rows = []

    print("\n========== INCORRECT PREDICTION EXAMPLES ==========")

    for _, row in examples.iterrows():

        resume_excerpt = shorten_text(row["resume"])
        jd_excerpt = shorten_text(row["jd"])

        print(f"\n---------- CASE {row['case_number']} ----------")

        print(f"Actual label: {row['label']}")
        print(f"Predicted label: {row['predicted_label']}")
        print(f"Error: {row['error_type']}")

        print("\nResume excerpt:")
        print(resume_excerpt)

        print("\nJob description excerpt:")
        print(jd_excerpt)

        output_rows.append({
            "case_number": row["case_number"],
            "actual_label": row["label"],
            "predicted_label": row["predicted_label"],
            "error_type": row["error_type"],
            "resume_domain": row.get("resume_domain", ""),
            "jd_domain": row.get("jd_domain", ""),
            "resume_excerpt": resume_excerpt,
            "job_description_excerpt": jd_excerpt
        })

    # 7. Save five examples
    examples_df = pd.DataFrame(output_rows)

    examples_path = (
        REPORT_DIR / "five_error_analysis_examples.csv"
    )

    examples_df.to_csv(
        examples_path,
        index=False
    )

    # 8. Generate written report
    report_path = REPORT_DIR / "error_analysis.md"

    with open(report_path, "w", encoding="utf-8") as file:

        file.write("# TalentMatch AI - Error Analysis\n\n")

        file.write("## Overall results\n\n")
        file.write(f"- Test records: {len(df)}\n")
        file.write(f"- Correct predictions: {len(df) - len(errors)}\n")
        file.write(f"- Incorrect predictions: {len(errors)}\n")
        file.write(
            f"- Error rate: {len(errors) / len(df) * 100:.2f}%\n\n"
        )

        file.write("## Error distribution\n\n")
        file.write("```text\n")
        file.write(error_distribution.to_string(index=False))
        file.write("\n```\n\n")

        file.write("## Five incorrect prediction examples\n\n")

        for _, row in examples.iterrows():

            file.write(
                f"### Case {row['case_number']}\n\n"
            )

            file.write(f"- Actual: {row['label']}\n")
            file.write(f"- Predicted: {row['predicted_label']}\n")
            file.write(f"- Error type: {row['error_type']}\n\n")

            file.write("**Resume excerpt:**\n\n")
            file.write(shorten_text(row["resume"]) + "\n\n")

            file.write("**Job description excerpt:**\n\n")
            file.write(shorten_text(row["jd"]) + "\n\n")

        file.write("## Possible root causes\n\n")

        causes = [
            "Class imbalance: No Fit examples dominate the dataset.",
            "Dataset distribution shift: training and test data come from different sources.",
            "Keyword limitations: TF-IDF and vocabulary-based features may miss synonyms and transferable skills.",
            "Context limitations: skill counts do not fully capture proficiency or practical experience.",
            "Label uncertainty: generated dataset labels may not represent verified recruiter decisions."
        ]

        for cause in causes:
            file.write(f"- {cause}\n")

        file.write("\n## Potential improvements\n\n")

        improvements = [
            "Review class weights and decision thresholds.",
            "Add semantic skill matching and synonym handling.",
            "Improve mandatory and preferred requirement extraction.",
            "Evaluate on a manually reviewed, representative dataset.",
            "Monitor class-wise performance and distribution drift."
        ]

        for improvement in improvements:
            file.write(f"- {improvement}\n")

    print("\n========== FILES SAVED ==========")
    print(f"Error distribution: {REPORT_DIR / 'error_distribution.csv'}")
    print(f"Five examples: {examples_path}")
    print(f"Written report: {report_path}")

    print("\nError analysis completed successfully!")


if __name__ == "__main__":
    main()
