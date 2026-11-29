
import re
import html
import unicodedata
from pathlib import Path

import pandas as pd


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"


def clean_text(text):
    """
    Clean resume or job description text.

    Preserves line breaks and important technical terms.
    """

    # Handle missing values
    if pd.isna(text):
        return ""

    text = str(text)

    # Normalize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Decode HTML entities
    text = html.unescape(text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove invisible control characters,
    # but preserve newlines and tabs
    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Cc"
        or char in "\n\t\r"
    )

    # Normalize Windows and Mac line endings
    text = re.sub(r"\r\n?", "\n", text)

    # Replace tabs with spaces
    text = re.sub(r"[ \t]+", " ", text)

    # Remove unnecessary spaces around line breaks
    text = re.sub(r" *\n *", "\n", text)

    # Limit excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove unnecessary spaces
    # without removing meaningful line breaks
    text = "\n".join(
        line.strip()
        for line in text.split("\n")
    )

    return text.strip()


def preprocess_dataset(input_path, output_path):
    """
    Load a dataset, clean resume and JD columns,
    and save the cleaned dataset.
    """

    print(f"\nLoading dataset: {input_path}")

    df = pd.read_parquet(input_path)

    required_columns = ["resume", "jd", "label"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Required column '{column}' is missing."
            )

    print("Original records:", len(df))

    # Clean resume and job description
    df["clean_resume"] = df["resume"].apply(clean_text)
    df["clean_jd"] = df["jd"].apply(clean_text)

    # Check for empty text
    empty_resume = (df["clean_resume"] == "").sum()
    empty_jd = (df["clean_jd"] == "").sum()

    # Calculate cleaned text lengths
    df["resume_length"] = df["clean_resume"].str.len()
    df["jd_length"] = df["clean_jd"].str.len()

    # Count duplicate resume-JD pairs
    # without deleting any records
    duplicate_pairs = df.duplicated(
        subset=["clean_resume", "clean_jd"]
    ).sum()

    # Create output directory
    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save cleaned dataset
    df.to_parquet(output_path, index=False)

    print("\n========== PREPROCESSING SUMMARY ==========")
    print("Total records:", len(df))
    print("Empty resumes:", empty_resume)
    print("Empty job descriptions:", empty_jd)
    print("Duplicate resume-JD pairs:", duplicate_pairs)

    print(
        "Average cleaned resume length:",
        round(df["resume_length"].mean(), 2)
    )

    print(
        "Average cleaned JD length:",
        round(df["jd_length"].mean(), 2)
    )

    print("Saved to:", output_path)

    return df


def main():

    train_input = DATA_DIR / "train_data.parquet"
    test_input = DATA_DIR / "test_data.parquet"

    train_output = DATA_DIR / "train_cleaned.parquet"
    test_output = DATA_DIR / "test_cleaned.parquet"

    print("======================================")
    print(" TALENTMATCH AI - DATA PREPROCESSING")
    print("======================================")

    # Process training dataset
    train_df = preprocess_dataset(
        train_input,
        train_output
    )

    # Process testing dataset
    test_df = preprocess_dataset(
        test_input,
        test_output
    )

    print("\n========== FINAL DATASET STATUS ==========")
    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))
    print("Preprocessing completed successfully!")


if __name__ == "__main__":
    main()
