
import re


# Canonical skill names mapped to commonly used resume/JD variations.
# Ambiguous short forms are deliberately excluded unless context is clear.
SKILL_ALIASES = {
    "Python": ["python"],
    "Java": ["java"],
    "JavaScript": ["javascript", "js"],
    "TypeScript": ["typescript"],
    "C": ["programming in c", " c programming"],
    "C++": ["c++"],
    "C#": ["c sharp", "c#"],
    ".NET": [".net", "dotnet"],
    "PHP": ["php"],
    "Ruby": ["ruby"],
    "Go": ["golang", "go language"],

    "SQL": ["sql", "structured query language"],
    "MySQL": ["mysql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MongoDB": ["mongodb", "mongo db"],
    "Oracle Database": ["oracle database", "oracle sql"],
    "SQLite": ["sqlite"],
    "Redis": ["redis"],

    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    "React": ["react", "reactjs"],
    "Angular": ["angular", "angularjs"],
    "Vue.js": ["vue.js", "vuejs"],
    "Node.js": ["node.js", "nodejs", "node js"],
    "Express.js": ["express.js", "expressjs"],
    "Flask": ["flask"],
    "Django": ["django"],
    "FastAPI": ["fastapi"],
    "Spring Boot": ["spring boot"],
    "REST API": ["rest api", "restful api", "rest apis"],
    "GraphQL": ["graphql"],

    "Machine Learning": ["machine learning"],
    "Deep Learning": ["deep learning"],
    "Natural Language Processing": [
        "natural language processing",
        "nlp",
    ],
    "Artificial Intelligence": ["artificial intelligence"],
    "Computer Vision": ["computer vision"],
    "Generative AI": ["generative ai", "gen ai"],
    "Large Language Models": [
        "large language models",
        "large language model",
        "llm",
        "llms",
    ],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "Scikit-learn": ["scikit-learn", "scikit learn", "sklearn"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Matplotlib": ["matplotlib"],
    "OpenCV": ["opencv"],

    "Data Analysis": ["data analysis", "data analytics"],
    "Data Science": ["data science"],
    "Data Engineering": ["data engineering"],
    "Data Visualization": ["data visualization"],
    "Power BI": ["power bi", "powerbi"],
    "Tableau": ["tableau"],
    "Microsoft Excel": [
        "microsoft excel",
        "ms excel",
        "excel",
    ],
    "Statistics": ["statistics", "statistical analysis"],

    "Hadoop": ["hadoop"],
    "Apache Spark": ["apache spark", "pyspark"],
    "Apache Hive": ["apache hive", "hive"],
    "Apache Kafka": ["apache kafka", "kafka"],
    "ETL": ["etl", "extract transform load"],

    "AWS": ["aws", "amazon web services"],
    "Microsoft Azure": ["microsoft azure", "azure"],
    "Google Cloud": ["google cloud", "gcp"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Jenkins": ["jenkins"],
    "CI/CD": ["ci/cd", "continuous integration", "continuous delivery"],

    "Git": ["git"],
    "GitHub": ["github"],
    "Linux": ["linux"],
    "Windows": ["windows"],
    "Bash": ["bash", "shell scripting"],

    "Data Structures and Algorithms": [
        "data structures and algorithms",
        "data structures",
        "algorithms",
        "dsa",
    ],
    "Object-Oriented Programming": [
        "object-oriented programming",
        "object oriented programming",
        "oop",
    ],
    "DBMS": [
        "dbms",
        "database management systems",
        "database management system",
    ],
    "Computer Networks": [
        "computer networks",
        "computer networking",
    ],
    "Operating Systems": ["operating systems", "operating system"],
    "Software Testing": ["software testing"],
    "Agile": ["agile methodology", "agile"],
    "Scrum": ["scrum"],
    "Cybersecurity": ["cybersecurity", "cyber security"],
    "Network Security": ["network security"],
    "Data Mining": ["data mining"],
    "Blockchain": ["blockchain"],
}


def _normalise_text(text):
    """Normalise text without removing meaningful technical symbols."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = text.replace("â€“", "-").replace("â€”", "-")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _make_pattern(alias):
    """
    Build a phrase-aware regex.

    Word boundaries prevent matching a skill inside a larger unrelated word.
    Spaces in multi-word aliases may be represented by any whitespace.
    """
    alias = _normalise_text(alias)
    escaped = re.escape(alias)
    escaped = escaped.replace(r"\ ", r"\s+")

    starts_with_symbol = alias.startswith((".", "#", "+"))
    ends_with_symbol = alias.endswith((".", "#", "+"))

    left = r"(?<![a-zA-Z0-9])" if starts_with_symbol else r"\b"
    right = r"(?![a-zA-Z0-9])" if ends_with_symbol else r"\b"

    return re.compile(left + escaped + right, re.IGNORECASE)


def build_skill_pattern(alias):
    """Public helper retained for compatibility with earlier code."""
    return _make_pattern(alias)


def extract_skill_details(text):
    """
    Extract canonical skills and the text evidence that triggered each match.
    """
    normalised = _normalise_text(text)
    details = {}

    if not normalised:
        return details

    for canonical_name, aliases in SKILL_ALIASES.items():
        matched_phrases = []

        for alias in aliases:
            pattern = _make_pattern(alias)

            for match in pattern.finditer(normalised):
                matched_phrases.append(match.group(0))

        if matched_phrases:
            details[canonical_name] = sorted(set(matched_phrases))

    return details


def extract_skills(text):
    """Return the unique canonical skill names found in the text."""
    return sorted(extract_skill_details(text).keys())


def compare_skills(resume_text, job_text):
    """
    Compare resume skills with job-description skills.

    Skill coverage is a simple equal-weight baseline:
        matched job skills / total detected job skills.

    It does not yet distinguish mandatory from preferred requirements.
    """
    resume_details = extract_skill_details(resume_text)
    job_details = extract_skill_details(job_text)

    resume_skills = set(resume_details.keys())
    job_skills = set(job_details.keys())

    matched_skills = sorted(resume_skills.intersection(job_skills))
    missing_skills = sorted(job_skills.difference(resume_skills))
    additional_skills = sorted(resume_skills.difference(job_skills))

    if job_skills:
        skill_coverage = len(matched_skills) / len(job_skills)
    else:
        skill_coverage = 0.0

    if not job_skills:
        interpretation = (
            "No recognised technical skills were detected in the job "
            "description, so skill coverage cannot be meaningfully assessed."
        )
    elif skill_coverage >= 0.8:
        interpretation = "Strong detected skill overlap."
    elif skill_coverage >= 0.5:
        interpretation = "Moderate detected skill overlap."
    else:
        interpretation = "Limited detected skill overlap."

    return {
        "resume_skills": sorted(resume_skills),
        "job_skills": sorted(job_skills),
        "matched_skills": matched_skills,
        "not_evidenced_in_resume": missing_skills,
        "additional_resume_skills": additional_skills,
        "skill_coverage": round(skill_coverage, 4),
        "resume_skill_details": resume_details,
        "job_skill_details": job_details,
        "interpretation": interpretation,
    }
