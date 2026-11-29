
"""
TalentMatch AI - General Candidate Prediction Engine

Main function:
    predict(resume, job_description)
"""

from pathlib import Path

import joblib
import pandas as pd

from src.resume_parser import parse_resume
from src.job_parser import parse_job_description
from src.skill_extractor import compare_skills, extract_skill_details
from src.feature_engineering import build_feature_dataframe
from src.scoring import calculate_compatibility_score


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "best_model.joblib"
VECTORIZER_PATH = ROOT / "models" / "tfidf_vectorizer.joblib"


def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run python -m src.train")

    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError("TF-IDF vectorizer not found. Run python -m src.train")

    return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)


def safe_float(value, default=0.0):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def extract_skill_names(text):
    return set(extract_skill_details(text).keys())


def build_experience_assessment(features, resume_data, job_data):
    requirement_found = bool(
        safe_float(features.get("experience_requirement_found"))
    )
    evidence_found = bool(
        safe_float(features.get("resume_experience_evidence_found"))
    )

    required_years = safe_float(
        features.get("required_experience_years")
    )
    extracted_years = safe_float(
        features.get("resume_experience_years_evidence")
    )

    if not requirement_found:
        status = "No clear numeric experience requirement detected."
    elif not evidence_found:
        status = "Experience evidence was not clearly identified."
    elif extracted_years >= required_years:
        status = (
            "Extracted duration appears to meet the requirement, "
            "but employment duration is unverified."
        )
    else:
        status = (
            "Extracted duration appears below the requirement; "
            "manual verification is necessary."
        )

    return {
        "requirement_detected": requirement_found,
        "resume_duration_evidence_found": evidence_found,
        "required_years": required_years if requirement_found else None,
        "maximum_duration_mentioned": (
            extracted_years if evidence_found else None
        ),
        "assessment": status,
        "verification_status": "unverified",
        "warning": (
            "A duration mention may refer to a project, internship, "
            "training or employment period. It is not verified "
            "professional experience."
        ),
    }


def build_education_assessment(features, resume_data, job_data):
    requirement_found = bool(
        safe_float(features.get("education_requirement_found"))
    )
    evidence_found = bool(
        safe_float(features.get("resume_education_evidence_found"))
    )
    level_match = bool(
        safe_float(features.get("education_level_match"))
    )

    if not requirement_found:
        status = "No clear education requirement detected."
    elif not evidence_found:
        status = "Education evidence was not clearly identified."
    elif level_match:
        status = "Extracted education evidence appears compatible."
    else:
        status = "Extracted education level may not meet the requirement."

    return {
        "requirement_detected": requirement_found,
        "resume_education_evidence_found": evidence_found,
        "job_education_requirements": job_data.get(
            "education_requirements", []
        ),
        "assessment": status,
        "verification_status": "provisional",
        "warning": "Education extraction is approximate and requires verification.",
    }


def predict(resume, job_description):
    if not isinstance(resume, str) or not resume.strip():
        raise ValueError("Resume text cannot be empty.")

    if not isinstance(job_description, str) or not job_description.strip():
        raise ValueError("Job description cannot be empty.")

    bundle, vectorizer = load_artifacts()

    resume_data = parse_resume(resume)
    job_data = parse_job_description(job_description)

    skill_data = compare_skills(resume, job_description)

    resume_skills = set(skill_data.get("resume_skills", []))
    all_job_skills = set(skill_data.get("job_skills", []))

    # Extract skills from explicitly mandatory and required sections.
    mandatory_text = " ".join(
        job_data.get("mandatory_requirements", [])
        + job_data.get("required_skills", [])
    )

    # Extract skills from explicitly preferred requirements.
    preferred_text = " ".join(
        job_data.get("preferred_requirements", [])
    )

    mandatory_skills = extract_skill_names(mandatory_text)
    preferred_skills = extract_skill_names(preferred_text)

    # If a skill appears in both groups, mandatory takes priority.
    preferred_skills -= mandatory_skills

    priority_note = None

    # If no explicit mandatory skills were identified, treat the
    # other detected job skills as core comparison skills.
    if not mandatory_skills and all_job_skills:
        mandatory_skills = all_job_skills - preferred_skills
        priority_note = (
            "No explicit mandatory skill list was identified. "
            "Other detected job skills were treated as core skills."
        )

    matched_mandatory = sorted(
        resume_skills.intersection(mandatory_skills)
    )
    missing_mandatory = sorted(
        mandatory_skills.difference(resume_skills)
    )

    matched_preferred = sorted(
        resume_skills.intersection(preferred_skills)
    )
    missing_preferred = sorted(
        preferred_skills.difference(resume_skills)
    )

    mandatory_coverage = (
        len(matched_mandatory) / len(mandatory_skills)
        if mandatory_skills else None
    )

    preferred_coverage = (
        len(matched_preferred) / len(preferred_skills)
        if preferred_skills else None
    )

    # Prepare model features using the existing training pipeline.
    input_df = pd.DataFrame([
        {
            "clean_resume": resume,
            "clean_jd": job_description,
        }
    ])

    feature_df = build_feature_dataframe(
        input_df,
        vectorizer=vectorizer,
    )

    feature_columns = bundle.get("feature_columns")

    if feature_columns:
        missing_columns = [
            column for column in feature_columns
            if column not in feature_df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing model features: {missing_columns}"
            )

        model_input = feature_df[feature_columns]
    else:
        model_input = feature_df

    model = bundle["model"]

    predicted_label = str(model.predict(model_input)[0])

    confidence = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(model_input)[0]
        confidence = round(float(max(probabilities)), 4)

    features = {
        key: safe_float(value)
        for key, value in feature_df.iloc[0].to_dict().items()
    }

    overall_skill_coverage = safe_float(
        skill_data.get("skill_coverage", 0.0)
    )

    score_data = calculate_compatibility_score(
        mandatory_skill_coverage=mandatory_coverage,
        preferred_skill_coverage=preferred_coverage,
        mandatory_skill_count=len(mandatory_skills),
        preferred_skill_count=len(preferred_skills),
        semantic_similarity=features.get(
            "tfidf_cosine_similarity", 0
        ),
        experience_requirement_found=bool(
            features.get("experience_requirement_found", 0)
        ),
        experience_evidence_found=bool(
            features.get("resume_experience_evidence_found", 0)
        ),
        experience_evidence_meets_requirement=bool(
            features.get("experience_evidence_meets_requirement", 0)
        ),
        education_requirement_found=bool(
            features.get("education_requirement_found", 0)
        ),
        education_evidence_found=bool(
            features.get("resume_education_evidence_found", 0)
        ),
        education_level_match=bool(
            features.get("education_level_match", 0)
        ),
    )

    experience = build_experience_assessment(
        features, resume_data, job_data
    )

    education = build_education_assessment(
        features, resume_data, job_data
    )

    explanations = [
        (
            f"{len(matched_mandatory)} of {len(mandatory_skills)} "
            "identified mandatory skills were evidenced."
        ),
        (
            f"{len(missing_mandatory)} mandatory skills were "
            "not evidenced in the resume."
        ),
        (
            f"{len(matched_preferred)} of {len(preferred_skills)} "
            "identified preferred skills were evidenced."
        ),
        (
            f"Overall detected skill coverage is "
            f"{round(overall_skill_coverage * 100, 2)}%."
        ),
        experience["assessment"],
        education["assessment"],
        (
            "ML prediction and compatibility score are separate assessments."
        ),
    ]

    if priority_note:
        explanations.append(priority_note)

    return {
        "success": True,

        "candidate_evaluation": {
            "ml_prediction": predicted_label,
            "ml_prediction_confidence": confidence,
            "model_name": bundle.get("model_name", "Trained classifier"),
            "compatibility_score": score_data["compatibility_score"],
            "suitability": score_data["suitability"],
            "score_type": score_data["score_type"],
            "score_breakdown": score_data["components"],
            "available_score_weight_percentage": (
                score_data["available_weight_percentage"]
            ),
            "missing_mandatory_skill_count": (
                score_data["missing_mandatory_skill_count"]
            ),
        },

        "skills": {
            "matched_skills": skill_data.get("matched_skills", []),
            "not_evidenced_in_resume": skill_data.get(
                "not_evidenced_in_resume", []
            ),
            "additional_resume_skills": skill_data.get(
                "additional_resume_skills", []
            ),
            "skill_coverage_percentage": round(
                overall_skill_coverage * 100, 2
            ),
            "mandatory_skills": sorted(mandatory_skills),
            "matched_mandatory_skills": matched_mandatory,
            "missing_mandatory_skills": missing_mandatory,
            "preferred_skills": sorted(preferred_skills),
            "matched_preferred_skills": matched_preferred,
            "missing_preferred_skills": missing_preferred,
            "mandatory_skill_coverage_percentage": (
                round(mandatory_coverage * 100, 2)
                if mandatory_coverage is not None else None
            ),
            "preferred_skill_coverage_percentage": (
                round(preferred_coverage * 100, 2)
                if preferred_coverage is not None else None
            ),
            "priority_note": priority_note,
            "resume_skill_details": skill_data.get(
                "resume_skill_details", {}
            ),
            "job_skill_details": skill_data.get(
                "job_skill_details", {}
            ),
        },

        "experience_assessment": experience,
        "qualification_assessment": education,

        "job_requirements": {
            "mandatory": job_data.get("mandatory_requirements", []),
            "required_skills": job_data.get("required_skills", []),
            "preferred": job_data.get("preferred_requirements", []),
            "experience": job_data.get("experience_requirements", []),
            "education": job_data.get("education_requirements", []),
            "note": "Requirement extraction is rule-based and may need verification.",
        },

        "resume_sections_detected": resume_data.get(
            "section_status", {}
        ),

        "explanations": explanations,

        "limitations": [
            "The skill vocabulary may not recognize every skill or synonym.",
            "Requirement priority is inferred from job-description wording.",
            "A skill not evidenced in a resume is not proof the candidate lacks it.",
            "Mentioned experience durations are not verified employment history.",
            "Education extraction is approximate and requires verification.",
            "The ML model was trained on generated/synthetic data.",
            "ML confidence is not a calibrated probability.",
            "The compatibility score is not a probability of hiring.",
        ],
    }


if __name__ == "__main__":
    import json

    sample_resume = """
    Backend Developer.
    Skills: Java, SQL, REST API, Git, Docker.
    Bachelor of Engineering in Computer Science.
    """

    sample_job = """
    Software Developer

    Required Skills:
    Java
    SQL
    REST API

    Mandatory Requirements:
    Minimum 2 years of software development experience.

    Preferred Requirements:
    Docker is good to have.
    AWS knowledge is preferred.

    Bachelor's degree in Computer Science.
    """

    print(json.dumps(
        predict(sample_resume, sample_job),
        indent=4,
        ensure_ascii=False,
    ))
