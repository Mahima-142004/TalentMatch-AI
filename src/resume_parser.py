
import re


SECTION_ALIASES = {
    "summary": [
        "professional summary",
        "career summary",
        "summary",
        "career objective",
        "objective",
        "profile",
        "about me",
        "professional profile",
    ],
    "experience": [
        "professional experience",
        "work experience",
        "work history",
        "employment history",
        "employment",
        "experience",
    ],
    "internships": [
        "internship experience",
        "internships",
        "internship",
        "industrial training",
        "training experience",
    ],
    "education": [
        "educational qualifications",
        "academic background",
        "education",
        "academic qualifications",
        "qualifications",
    ],
    "projects": [
        "academic projects",
        "personal projects",
        "project experience",
        "projects",
        "key projects",
    ],
    "certifications": [
        "certifications and licenses",
        "certifications",
        "certificates",
        "licenses",
        "training and certifications",
        "courses and certifications",
    ],
    "skills": [
        "technical skills",
        "core competencies",
        "technical expertise",
        "key skills",
        "skills",
        "technologies",
        "technical proficiencies",
    ],
    "achievements": [
        "achievements and certifications",
        "achievements",
        "awards and achievements",
        "awards",
        "accomplishments",
    ],
    "activities": [
        "extracurricular activities",
        "positions of responsibility",
        "leadership activities",
        "activities",
        "volunteering",
    ],
}


DURATION_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*\+?\s*"
    r"(years?|yrs?|months?|mos?)\b",
    re.IGNORECASE,
)


def normalize_resume_text(text):
    """Clean extracted resume text while preserving section line breaks."""
    if not isinstance(text, str):
        return ""

    text = text.replace("\x00", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u2022", "\n")
    text = text.replace("\uf0b7", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def _normalise_heading(line):
    """Remove common Markdown, numbering and punctuation from a heading."""
    value = line.strip()

    value = re.sub(r"^\s*#{1,6}\s*", "", value)
    value = re.sub(r"^\s*[-*•]+\s*", "", value)
    value = re.sub(r"^\s*\d+[\).]\s*", "", value)
    value = value.strip("*_# :\t")

    return re.sub(r"\s+", " ", value).strip().lower()


def _build_heading_lookup():
    lookup = {}

    for section, aliases in SECTION_ALIASES.items():
        for alias in aliases:
            lookup[_normalise_heading(alias)] = section

    return lookup


HEADING_LOOKUP = _build_heading_lookup()


def detect_heading_positions(text):
    """
    Detect section headings at the beginning of lines.

    This avoids treating ordinary occurrences of words such as
    'experience' inside paragraphs as section headings.
    """
    positions = []

    for match in re.finditer(r"(?m)^[ \t]*(.*?)[ \t]*$", text):
        original_line = match.group(1).strip()

        if not original_line:
            continue

        normalised = _normalise_heading(original_line)

        if normalised in HEADING_LOOKUP:
            positions.append(
                {
                    "start": match.start(),
                    "end": match.end(),
                    "section": HEADING_LOOKUP[normalised],
                    "heading": original_line,
                }
            )

    return positions


def extract_sections(text):
    """Extract recognised resume sections using their heading positions."""
    positions = detect_heading_positions(text)

    sections = {
        section: ""
        for section in SECTION_ALIASES
    }

    if not positions:
        sections["full_text"] = text
        return sections

    for index, heading in enumerate(positions):
        content_start = heading["end"]
        content_end = (
            positions[index + 1]["start"]
            if index + 1 < len(positions)
            else len(text)
        )

        content = text[content_start:content_end].strip()
        section_name = heading["section"]

        if content:
            if sections[section_name]:
                sections[section_name] += "\n" + content
            else:
                sections[section_name] = content

    sections["full_text"] = text

    return sections


def extract_experience_mentions(text):
    """
    Extract duration mentions.

    These are text mentions only. They are not verified professional
    employment duration and may refer to projects, internships or training.
    """
    mentions = []

    for match in DURATION_PATTERN.finditer(text):
        value = float(match.group(1))
        unit = match.group(2).lower()

        if unit.startswith(("year", "yr")):
            years = value
        else:
            years = value / 12.0

        mentions.append(
            {
                "text": match.group(0),
                "value": value,
                "unit": unit,
                "years_equivalent": round(years, 2),
                "start": match.start(),
                "end": match.end(),
            }
        )

    return mentions


def parse_resume(resume_text):
    """Parse resume text into sections and basic evidence fields."""
    text = normalize_resume_text(resume_text)

    sections = extract_sections(text)
    experience_mentions = extract_experience_mentions(text)

    section_status = {
        section: bool(sections.get(section, "").strip())
        for section in SECTION_ALIASES
    }

    # Preserve the original section-status keys for existing consumers.
    section_status.update({
        "summary": bool(sections.get("summary", "").strip()),
        "experience": bool(sections.get("experience", "").strip()),
        "education": bool(sections.get("education", "").strip()),
        "certifications": bool(sections.get("certifications", "").strip()),
        "skills": bool(sections.get("skills", "").strip()),
    })

    return {
        "resume_available": bool(text),
        "full_text": text,
        "sections": sections,
        "experience_mentions": experience_mentions,
        "total_professional_experience": None,
        "experience_note": (
            "Duration mentions are extracted from resume text but are not "
            "verified as total professional employment experience. They "
            "may refer to projects, internships, training or other contexts."
        ),
        "section_status": section_status,
    }
