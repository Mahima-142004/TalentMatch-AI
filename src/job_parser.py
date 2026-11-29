
import re
import json


MANDATORY_INDICATORS = (
    "must have",
    "mandatory",
    "minimum",
    "at least",
    "essential",
    "need to have",
    "required to",
)

PREFERRED_INDICATORS = (
    "preferred",
    "good to have",
    "nice to have",
    "bonus",
    "desirable",
    "optional",
)

MANDATORY_HEADINGS = {
    "mandatory",
    "mandatory requirements",
    "mandatory skills",
    "required",
    "requirements",
    "required requirements",
    "required qualifications",
    "must have",
    "must have requirements",
    "minimum qualifications",
    "essential requirements",
    "mandatory requirements and skills",
}

REQUIRED_SKILL_HEADINGS = {
    "required skills",
    "required skill set",
    "technical skills",
    "required technical skills",
    "key skills",
}

PREFERRED_HEADINGS = {
    "preferred",
    "preferred requirements",
    "preferred skills",
    "preferred qualifications",
    "good to have",
    "nice to have",
    "desirable qualifications",
    "preferred requirements and skills",
}

NON_REQUIREMENT_HEADINGS = {
    "job description",
    "job summary",
    "summary",
    "about the role",
    "role overview",
    "responsibilities",
    "key responsibilities",
    "roles and responsibilities",
    "duties",
    "key duties",
    "experience",
    "experience required",
    "work experience",
    "education",
    "educational qualification",
    "educational qualifications",
    "qualification",
    "qualifications",
    "skills",
    "other skills",
    "company overview",
    "benefits",
    "what you will do",
    "what we offer",
    "about the company",
    "job details",
}

EXPERIENCE_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*\+?\s*"
    r"(years?|yrs?|months?|mos?)\b"
    r"(?:\s+of)?"
    r"(?:\s+[a-z][a-z/-]*){0,5}"
    r"\s+experience\b",
    re.IGNORECASE,
)

EDUCATION_PATTERNS = [
    (r"\bph\.?\s*d\.?\b|\bdoctorate\b", "PhD"),
    (r"\bmaster'?s\b|\bm\.?tech\b|\bm\.?e\.?\b|\bmba\b", "Master's"),
    (
        r"\bbachelor'?s\b|\bb\.?tech\b|\bb\.?e\.?\b"
        r"|\bb\.?sc\b|\bbca\b",
        "Bachelor's",
    ),
    (r"\bdiploma\b", "Diploma"),
]


def normalize_text(text):
    if not isinstance(text, str):
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def clean_markdown(text):
    text = text.strip()
    text = re.sub(r"\\([#*_\-])", r"\1", text)
    text = re.sub(r"^\s*#{1,6}\s*", "", text)
    text = text.replace("**", "").replace("__", "")
    text = text.replace("*", "").replace("_", "")
    text = text.replace("`", "")
    return text.strip()


def normalize_heading(text):
    text = clean_markdown(text).lower()
    text = re.sub(r"[:\s]+$", "", text)
    text = re.sub(r"[^a-z0-9 ]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text):
    text = normalize_text(text)

    parts = re.split(
        r"\n+|(?<=[.!?])\s+|;\s*",
        text,
    )

    results = []

    for part in parts:
        part = clean_markdown(part)

        part = re.sub(
            r"^\s*[\-\u2022\u25aa\u25ab\u25cf\u25e6\u25a0]\s*",
            "",
            part,
        )

        part = re.sub(r"^\s*\d+[.)]\s*", "", part)
        part = part.strip()

        if part:
            results.append(part)

    return results


def is_heading(sentence):
    heading = normalize_heading(sentence)

    return heading in (
        MANDATORY_HEADINGS
        | REQUIRED_SKILL_HEADINGS
        | PREFERRED_HEADINGS
        | NON_REQUIREMENT_HEADINGS
    )


def classify_requirements(job_description):
    sentences = split_sentences(job_description)

    mandatory = []
    preferred = []
    required_skills = []

    current_section = None

    for sentence in sentences:
        heading = normalize_heading(sentence)
        lower = sentence.lower().strip()

        if heading in MANDATORY_HEADINGS:
            current_section = "mandatory"
            continue

        if heading in REQUIRED_SKILL_HEADINGS:
            current_section = "required_skills"
            continue

        if heading in PREFERRED_HEADINGS:
            current_section = "preferred"
            continue

        if heading in NON_REQUIREMENT_HEADINGS:
            current_section = None
            continue

        if any(term in lower for term in MANDATORY_INDICATORS):
            mandatory.append(sentence)
            continue

        if any(term in lower for term in PREFERRED_INDICATORS):
            preferred.append(sentence)
            continue

        if current_section == "mandatory":
            mandatory.append(sentence)

        elif current_section == "required_skills":
            required_skills.append(sentence)

        elif current_section == "preferred":
            preferred.append(sentence)

    return {
        "mandatory": list(dict.fromkeys(mandatory)),
        "required_skills": list(dict.fromkeys(required_skills)),
        "preferred": list(dict.fromkeys(preferred)),
    }


def extract_experience_requirements(job_description):
    text = normalize_text(job_description)
    results = []

    for match in EXPERIENCE_PATTERN.finditer(text):
        value = float(match.group(1))
        unit = match.group(2).lower()

        if unit.startswith(("month", "mo")):
            years_equivalent = value / 12
        else:
            years_equivalent = value

        results.append({
            "text": match.group(0),
            "value": value,
            "unit": unit,
            "years_equivalent": round(years_equivalent, 2),
        })

    return results


def extract_education_requirements(job_description):
    text = normalize_text(job_description).lower()
    results = []

    for pattern, label in EDUCATION_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            results.append(label)

    return list(dict.fromkeys(results))


def parse_job_description(job_description):
    text = normalize_text(job_description)

    requirements = classify_requirements(text)
    experience = extract_experience_requirements(text)
    education = extract_education_requirements(text)

    return {
        "mandatory_requirements": requirements["mandatory"],
        "required_skills": requirements["required_skills"],
        "preferred_requirements": requirements["preferred"],
        "experience_requirements": experience,
        "education_requirements": education,
        "requirement_count": (
            len(requirements["mandatory"])
            + len(requirements["required_skills"])
            + len(requirements["preferred"])
            + len(experience)
            + len(education)
        ),
    }


if __name__ == "__main__":
    sample_job = """
    # Software Developer

    ## Required Skills
    - Java
    - SQL
    - REST API

    ## Mandatory Requirements
    - Minimum 2 years of software development experience.

    ## Preferred Requirements
    - Docker is good to have.
    - AWS knowledge is preferred.

    ## Responsibilities
    - Develop backend applications.

    ## Education
    Bachelor's degree in Computer Science.
    """

    print(json.dumps(
        parse_job_description(sample_job),
        indent=4,
        ensure_ascii=False,
    ))
