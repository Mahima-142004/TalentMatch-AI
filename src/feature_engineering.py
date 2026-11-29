
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from src.skill_extractor import compare_skills
except ImportError:
    from skill_extractor import compare_skills


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

EDUCATION_LEVELS = {
    "diploma": ["diploma"],
    "bachelor": [
        "bachelor", "b.e", "be", "b.tech", "btech",
        "b.sc", "bsc", "bca"
    ],
    "master": [
        "master", "m.e", "me", "m.tech", "mtech",
        "m.sc", "msc", "mca", "mba"
    ],
    "doctorate": ["phd", "ph.d", "doctorate", "doctoral"]
}

EXPERIENCE_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*\+?\s*"
    r"(years?|yrs?|months?|mos?)\b",
    flags=re.IGNORECASE
)


def safe_text(value):
    """Convert missing or non-string values into safe text."""
    if not isinstance(value, str):
        return ""
    return value.strip()


def extract_experience_years(text):
    """
    Extract explicitly mentioned durations.

    This is textual evidence, not verified employment experience.
    """
    text = safe_text(text)
    durations = []

    for match in EXPERIENCE_PATTERN.finditer(text):
        amount = float(match.group(1))
        unit = match.group(2).lower()

        if unit.startswith("month") or unit.startswith("mo"):
            amount /= 12

        durations.append(amount)

    return max(durations) if durations else None


def extract_education_levels(text):
    """Identify broad education levels mentioned in text."""
    text = safe_text(text).lower()
    found_levels = set()

    for level, terms in EDUCATION_LEVELS.items():
        for term in terms:
            pattern = (
                r"(?<![a-z0-9])"
                + re.escape(term)
                + r"(?![a-z0-9])"
            )

            if re.search(pattern, text):
                found_levels.add(level)
                break

    return found_levels


def calculate_education_features(resume, job_description):
    """
    Compare broad education-level evidence.

    Does not verify institution, degree authenticity,
    subject specialization, or qualification equivalence.
    """
    resume_levels = extract_education_levels(resume)
    job_levels = extract_education_levels(job_description)

    return {
        "education_requirement_found": int(bool(job_levels)),
        "resume_education_evidence_found": int(bool(resume_levels)),
        "education_level_match": int(
            bool(resume_levels.intersection(job_levels))
        )
    }


def calculate_experience_features(resume, job_description):
    """
    Compare explicitly mentioned experience durations.

    Missing evidence is kept separate from a confirmed shortfall.
    """
    resume_years = extract_experience_years(resume)
    required_years = extract_experience_years(job_description)

    resume_found = resume_years is not None
    requirement_found = required_years is not None

    if resume_found and requirement_found:
        gap = max(0.0, required_years - resume_years)
        meets_requirement = int(resume_years >= required_years)
    else:
        gap = 0.0
        meets_requirement = 0

    return {
        "resume_experience_evidence_found": int(resume_found),
        "experience_requirement_found": int(requirement_found),
        "resume_experience_years_evidence": (
            resume_years if resume_found else 0.0
        ),
        "required_experience_years": (
            required_years if requirement_found else 0.0
        ),
        "experience_years_gap": gap,
        "experience_evidence_meets_requirement": meets_requirement
    }


def calculate_basic_features(resume, job_description):
    """Calculate structured skill, length, experience and education features."""
    resume = safe_text(resume)
    job_description = safe_text(job_description)

    skill_result = compare_skills(resume, job_description)

    resume_skill_count = len(skill_result["resume_skills"])
    job_skill_count = len(skill_result["job_skills"])
    matched_skill_count = len(skill_result["matched_skills"])

    missing_skill_count = len(
        skill_result["not_evidenced_in_resume"]
    )

    skill_coverage = (
        matched_skill_count / job_skill_count
        if job_skill_count > 0
        else 0.0
    )

    resume_words = len(resume.split())
    job_words = len(job_description.split())

    features = {
        "resume_skill_count": resume_skill_count,
        "job_skill_count": job_skill_count,
        "matched_skill_count": matched_skill_count,
        "missing_skill_count": missing_skill_count,
        "additional_skill_count": len(
            skill_result["additional_resume_skills"]
        ),
        "skill_coverage": skill_coverage,
        "resume_character_count": len(resume),
        "job_character_count": len(job_description),
        "resume_word_count": resume_words,
        "job_word_count": job_words,
        "resume_job_word_ratio": (
            resume_words / job_words if job_words else 0.0
        )
    }

    features.update(
        calculate_experience_features(resume, job_description)
    )

    features.update(
        calculate_education_features(resume, job_description)
    )

    return features


def fit_similarity_vectorizer(resumes, job_descriptions):
    """
    Fit TF-IDF using training texts only.

    The returned vectorizer must be reused for validation and test data.
    """
    documents = []

    for resume, jd in zip(resumes, job_descriptions):
        documents.append(safe_text(resume))
        documents.append(safe_text(jd))

    if not documents or not any(text.strip() for text in documents):
        return None

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000,
        sublinear_tf=True
    )

    try:
        vectorizer.fit(documents)
    except ValueError:
        return None

    return vectorizer


def calculate_tfidf_similarities(
    resumes,
    job_descriptions,
    vectorizer
):
    """
    Calculate pairwise TF-IDF cosine similarities.

    IMPORTANT:
    This function only transforms documents. It never fits a vectorizer.
    """
    if len(resumes) != len(job_descriptions):
        raise ValueError(
            "Resume and job-description counts do not match."
        )

    if vectorizer is None:
        return [0.0] * len(resumes)

    documents = []

    for resume, jd in zip(resumes, job_descriptions):
        documents.append(safe_text(resume))
        documents.append(safe_text(jd))

    if not documents:
        return []

    matrix = vectorizer.transform(documents)

    similarities = []

    for index in range(len(resumes)):
        resume_vector = matrix[2 * index]
        job_vector = matrix[2 * index + 1]

        similarity = resume_vector.multiply(
            job_vector
        ).sum()

        similarities.append(float(similarity))

    return similarities


def build_feature_dataframe(
    dataframe,
    vectorizer=None,
    resume_column="clean_resume",
    jd_column="clean_jd"
):
    """
    Build numerical features.

    Pass a previously fitted vectorizer for validation/test data.

    If no vectorizer is passed, one is fitted on this dataframe.
    For model evaluation, explicitly fit it on training data first.
    """
    required_columns = [resume_column, jd_column]

    for column in required_columns:
        if column not in dataframe.columns:
            raise ValueError(
                f"Required column '{column}' is missing."
            )

    resumes = dataframe[resume_column].apply(safe_text).tolist()
    job_descriptions = dataframe[jd_column].apply(safe_text).tolist()

    print("Extracting structured features...")

    feature_rows = []

    for index, (resume, jd) in enumerate(
        zip(resumes, job_descriptions),
        start=1
    ):
        feature_rows.append(
            calculate_basic_features(resume, jd)
        )

        if index % 1000 == 0:
            print(f"Processed {index} records...")

    features_df = pd.DataFrame(feature_rows)

    if vectorizer is None:
        print("\nFitting TF-IDF vectorizer on supplied data...")
        vectorizer = fit_similarity_vectorizer(
            resumes,
            job_descriptions
        )

    print("\nCalculating TF-IDF text similarities...")

    features_df["tfidf_cosine_similarity"] = (
        calculate_tfidf_similarities(
            resumes,
            job_descriptions,
            vectorizer
        )
    )

    return features_df.fillna(0.0)


def main():
    """
    Generate exploratory training features and save a vectorizer.

    The corrected train.py will independently fit its vectorizer
    after splitting the raw training data.
    """
    input_path = DATA_DIR / "train_cleaned.parquet"
    output_path = DATA_DIR / "train_features.parquet"
    vectorizer_path = MODEL_DIR / "tfidf_vectorizer.joblib"

    print("\n======================================")
    print(" TALENTMATCH AI - FEATURE ENGINEERING")
    print("======================================")

    if not input_path.exists():
        raise FileNotFoundError(
            f"Cleaned training dataset not found: {input_path}"
        )

    dataframe = pd.read_parquet(input_path)

    print("\nTraining records:", len(dataframe))

    resumes = dataframe["clean_resume"].apply(safe_text).tolist()
    job_descriptions = dataframe["clean_jd"].apply(safe_text).tolist()

    vectorizer = fit_similarity_vectorizer(
        resumes,
        job_descriptions
    )

    features_df = build_feature_dataframe(
        dataframe,
        vectorizer=vectorizer
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    features_df.to_parquet(output_path, index=False)

    if vectorizer is not None:
        joblib.dump(vectorizer, vectorizer_path)

    print("\n========== FEATURE SUMMARY ==========")
    print("Records:", len(features_df))
    print("Numerical features:", len(features_df.columns))
    print("Missing values:", int(features_df.isna().sum().sum()))

    print("\nFeature columns:")
    for column in features_df.columns:
        print("-", column)

    print("\nSaved feature dataset:", output_path)

    if vectorizer is not None:
        print("Saved TF-IDF vectorizer:", vectorizer_path)

    print("\nFeature engineering completed successfully!")


if __name__ == "__main__":
    main()
