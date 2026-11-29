
from datasets import load_dataset
import pandas as pd
from itertools import islice
from pathlib import Path

DATASET_ID = "med2425/resume-job-fit-merged-v1"

# Number of records to use initially
TRAIN_SIZE = 12000
TEST_SIZE = 3000

# Project data folder
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def download_split(split_name, sample_size):
    print(f"\nLoading {split_name} dataset...")

    dataset = load_dataset(
        DATASET_ID,
        split=split_name,
        streaming=True
    )

    # Shuffle records to avoid taking only the first examples
    dataset = dataset.shuffle(seed=42, buffer_size=10000)

    records = list(islice(dataset, sample_size))

    dataframe = pd.DataFrame(records)

    return dataframe


def main():
    train_df = download_split("train", TRAIN_SIZE)
    test_df = download_split("test", TEST_SIZE)

    train_path = DATA_DIR / "train_data.parquet"
    test_path = DATA_DIR / "test_data.parquet"

    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path, index=False)

    print("\n========== DATASET SUMMARY ==========")

    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))

    print("\nTraining label distribution:")
    print(train_df["label"].value_counts())

    print("\nTesting label distribution:")
    print(test_df["label"].value_counts())

    print("\nTraining columns:")
    print(train_df.columns.tolist())

    print("\nFiles saved successfully:")
    print(train_path)
    print(test_path)


if __name__ == "__main__":
    main()

