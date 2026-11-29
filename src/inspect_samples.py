
import pandas as pd

df = pd.read_parquet("data/processed/train_data.parquet")

print("\n========== SAMPLE RESUME-JOB PAIRS ==========\n")

for i, row in df.head(5).iterrows():
    print(f"\nSAMPLE {i + 1}")
    print("-" * 60)

    print("LABEL:", row["label"])
    print("RESUME DOMAIN:", row["resume_domain"])
    print("JOB DOMAIN:", row["jd_domain"])
    print("SOURCE:", row["source"])

    print("\nRESUME (first 700 characters):")
    print(str(row["resume"])[:700])

    print("\nJOB DESCRIPTION (first 700 characters):")
    print(str(row["jd"])[:700])

    print("\n" + "=" * 60)

print("\nSample inspection completed.")
