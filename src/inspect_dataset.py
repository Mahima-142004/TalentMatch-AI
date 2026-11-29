
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
FIGURE_DIR = BASE_DIR / "reports" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Load datasets
train = pd.read_parquet(DATA_DIR / "train_data.parquet")
test = pd.read_parquet(DATA_DIR / "test_data.parquet")


def inspect_data(df, name):
    print(f"\n{'=' * 50}")
    print(f"{name} DATASET INSPECTION")
    print("=" * 50)

    print("\nShape:", df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nLabel distribution:")
    print(df["label"].value_counts())

    print("\nLabel percentages:")
    print((df["label"].value_counts(normalize=True) * 100).round(2))

    print("\nResume text length statistics:")
    print(df["resume"].fillna("").str.len().describe())

    print("\nJob description length statistics:")
    print(df["jd"].fillna("").str.len().describe())

    print("\nResume domain distribution:")
    print(df["resume_domain"].value_counts().head(10))

    print("\nJob domain distribution:")
    print(df["jd_domain"].value_counts().head(10))

    print("\nSource distribution:")
    print(df["source"].value_counts())


# Inspect both datasets
inspect_data(train, "TRAINING")
inspect_data(test, "TESTING")


# 1. Training label distribution
plt.figure(figsize=(8, 5))
train["label"].value_counts().plot(kind="bar")
plt.title("Training Dataset - Suitability Label Distribution")
plt.xlabel("Suitability")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "training_label_distribution.png")
plt.close()


# 2. Testing label distribution
plt.figure(figsize=(8, 5))
test["label"].value_counts().plot(kind="bar")
plt.title("Testing Dataset - Suitability Label Distribution")
plt.xlabel("Suitability")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "testing_label_distribution.png")
plt.close()


# 3. Resume length distribution
plt.figure(figsize=(8, 5))
train["resume"].fillna("").str.len().hist(bins=40)
plt.title("Distribution of Resume Text Length")
plt.xlabel("Number of Characters")
plt.ylabel("Number of Resumes")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "resume_length_distribution.png")
plt.close()


# 4. Job description length distribution
plt.figure(figsize=(8, 5))
train["jd"].fillna("").str.len().hist(bins=40)
plt.title("Distribution of Job Description Length")
plt.xlabel("Number of Characters")
plt.ylabel("Number of Job Descriptions")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "jd_length_distribution.png")
plt.close()


# 5. Resume domain distribution
plt.figure(figsize=(10, 5))
train["resume_domain"].value_counts().head(10).plot(kind="bar")
plt.title("Top 10 Resume Domains")
plt.xlabel("Domain")
plt.ylabel("Number of Records")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "resume_domain_distribution.png")
plt.close()


# Compare train and test label percentages
comparison = pd.DataFrame({
    "Training (%)": train["label"].value_counts(normalize=True) * 100,
    "Testing (%)": test["label"].value_counts(normalize=True) * 100
}).fillna(0)

print("\nTRAIN vs TEST LABEL PERCENTAGES:")
print(comparison.round(2))

print("\nEDA inspection completed.")
print("Charts saved in:", FIGURE_DIR)

