
"""
TalentMatch AI - Explainable Candidate Scoring

Unknown evidence is excluded from numerical scoring.
However, unverified mandatory requirements prevent a
confident Suitable classification.
"""


def calculate_compatibility_score(
    mandatory_skill_coverage,
    preferred_skill_coverage,
    mandatory_skill_count,
    preferred_skill_count,
    semantic_similarity,
    experience_requirement_found,
    experience_evidence_found,
    experience_evidence_meets_requirement,
    education_requirement_found,
    education_evidence_found,
    education_level_match,
):
    components = {}
    earned_weight = 0.0
    available_weight = 0.0

    mandatory_skill_count = int(mandatory_skill_count or 0)
    preferred_skill_count = int(preferred_skill_count or 0)

    # Mandatory skills: 45%
    if mandatory_skill_count > 0 and mandatory_skill_coverage is not None:
        value = max(0.0, min(1.0, float(mandatory_skill_coverage)))

        components["mandatory_skills"] = {
            "score": round(value * 100, 2),
            "weight": 45,
            "status": "assessed",
        }

        earned_weight += value * 45
        available_weight += 45
    else:
        components["mandatory_skills"] = {
            "score": None,
            "weight": 45,
            "status": "unknown",
        }

    # Preferred skills: 10%
    if preferred_skill_count > 0 and preferred_skill_coverage is not None:
        value = max(0.0, min(1.0, float(preferred_skill_coverage)))

        components["preferred_skills"] = {
            "score": round(value * 100, 2),
            "weight": 10,
            "status": "assessed",
        }

        earned_weight += value * 10
        available_weight += 10
    else:
        components["preferred_skills"] = {
            "score": None,
            "weight": 10,
            "status": "not_specified",
        }

    # Text similarity: 25%
    similarity = max(
        0.0,
        min(1.0, float(semantic_similarity or 0.0)),
    )

    components["text_similarity"] = {
        "score": round(similarity * 100, 2),
        "weight": 25,
        "status": "assessed",
        "note": "TF-IDF similarity, not complete semantic understanding.",
    }

    earned_weight += similarity * 25
    available_weight += 25

    # Experience: excluded until verified.
    components["experience"] = {
        "score": None,
        "weight": 10,
        "status": (
            "requires_verification"
            if experience_requirement_found
            else "not_required_or_not_detected"
        ),
        "note": (
            "Duration mentions are not verified employment history. "
            "Experience is excluded from numerical scoring."
        ),
    }

    # Education: 10%
    if education_requirement_found and education_evidence_found:
        education_value = 1.0 if education_level_match else 0.0

        components["education"] = {
            "score": education_value * 100,
            "weight": 10,
            "status": "provisional_evidence",
        }

        earned_weight += education_value * 10
        available_weight += 10
    else:
        components["education"] = {
            "score": None,
            "weight": 10,
            "status": (
                "unknown"
                if education_requirement_found
                else "not_required_or_not_detected"
            ),
        }

    # Calculate score using available evidence only.
    score = (
        earned_weight / available_weight * 100
        if available_weight > 0
        else 0.0
    )

    score = round(max(0.0, min(100.0, score)), 2)

    missing_mandatory = 0

    if mandatory_skill_count > 0 and mandatory_skill_coverage is not None:
        missing_mandatory = round(
            mandatory_skill_count * (1.0 - float(mandatory_skill_coverage))
        )

    # Unknown mandatory evidence prevents a confident Suitable label.
    experience_unverified = (
        bool(experience_requirement_found)
        and not bool(experience_evidence_found)
    )

    education_unverified = (
        bool(education_requirement_found)
        and not bool(education_evidence_found)
    )

    if score < 45:
        suitability = "Unsuitable"
    elif (
        missing_mandatory > 0
        or experience_unverified
        or education_unverified
    ):
        suitability = "Partially Suitable"
    elif score >= 70:
        suitability = "Suitable"
    else:
        suitability = "Partially Suitable"

    return {
        "compatibility_score": score,
        "suitability": suitability,
        "score_type": (
            "Explainable compatibility estimate, not hiring probability"
        ),
        "components": components,
        "available_weight_percentage": round(available_weight, 2),
        "missing_mandatory_skill_count": missing_mandatory,
        "experience_unverified": experience_unverified,
        "education_unverified": education_unverified,
    }
