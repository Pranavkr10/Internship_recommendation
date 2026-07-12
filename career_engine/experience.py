"""
Experience scoring module.

Evaluates work experience, internships, research, open source contributions,
and education against role expectations.
"""

import re


# Patterns that indicate different types of experience
_EXPERIENCE_PATTERNS = {
    "internship": [
        r"\bintern\b", r"\binternship\b", r"\btrainee\b",
    ],
    "research": [
        r"\bresearch\b", r"\bpaper\b", r"\bpublication\b",
        r"\bthesis\b", r"\bdissertation\b", r"\barxiv\b",
    ],
    "open source": [
        r"\bopen.?source\b", r"\bcontribut", r"\bpull.?request\b",
        r"\bgithub\b.*\bcontribut",
    ],
    "freelance": [
        r"\bfreelance\b", r"\bclient\b", r"\bcontract\b",
        r"\bself.?employed\b",
    ],
    "hackathon": [
        r"\bhackathon\b", r"\bcompetition\b", r"\bctf\b",
        r"\bcoding.?challenge\b", r"\bkaggle\b",
    ],
    "full_time": [
        r"\bemployee\b", r"\bfull.?time\b", r"\bsenior\b",
        r"\bjunior\b", r"\bmanager\b", r"\blead\b",
    ],
}

# Education level scores
_EDUCATION_SCORES = {
    "phd": 30, "doctorate": 30,
    "master": 25, "mtech": 25, "ms ": 25, "m.s.": 25, "mba": 20,
    "bachelor": 15, "btech": 15, "bs ": 15, "b.s.": 15, "b.e.": 15,
    "diploma": 8, "associate": 8,
    "certificate": 5, "certification": 5,
}


def _detect_experience_types(experience, raw_text):
    """Detect which experience types are present in the resume."""
    found = {}
    search_text = " ".join(experience or []) + " " + (raw_text or "")
    search_lower = search_text.lower()

    for exp_type, patterns in _EXPERIENCE_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, search_lower):
                found[exp_type] = True
                break

    return found


def _detect_years(experience, raw_text):
    """Try to detect years of experience from resume text."""
    search_text = " ".join(experience or []) + " " + (raw_text or "")
    # Match patterns like "2 years", "3+ years", "2 years of experience"
    matches = re.findall(
        r"(\d+)\s*\+?\s*years?\s*(?:of)?\s*(?:experience|exp)?",
        search_text, re.IGNORECASE
    )
    if matches:
        return max(int(m) for m in matches)
    return 0


def _detect_education_level(education):
    """Detect highest education level."""
    if not education:
        return "unknown", 0

    combined = " ".join(education).lower()
    best_level = "unknown"
    best_score = 0

    for keyword, score in _EDUCATION_SCORES.items():
        if keyword in combined and score > best_score:
            best_level = keyword
            best_score = score

    return best_level, best_score


def score_experience(experience, education, raw_text, role_profile):
    """
    Score experience and education against role expectations.

    Parameters
    ----------
    experience : list[str]
        Extracted experience strings from resume.
    education : list[str]
        Extracted education strings from resume.
    raw_text : str
        Full resume text for deeper scanning.
    role_profile : dict
        Role profile with expected_experience.

    Returns
    -------
    dict with keys: score, has, missing, years_detected, education_level
    """
    expected = role_profile.get("expected_experience", [])

    # Detect what experience types are present
    found_types = _detect_experience_types(experience, raw_text)
    years = _detect_years(experience, raw_text)
    edu_level, edu_score = _detect_education_level(education)

    # Match against expected experience
    has = list(found_types.keys())
    missing = [e for e in expected if e not in found_types]

    # Score components:
    # 1. Experience type coverage (0-40 points)
    if expected:
        coverage_score = (len(has) / max(len(expected), 1)) * 40
    else:
        coverage_score = 20 if has else 0

    # 2. Years of experience (0-25 points)
    years_score = min(25, years * 8)  # 1yr=8, 2yr=16, 3yr=24

    # 3. Education level (0-20 points)
    education_score = min(20, edu_score * 0.7)

    # 4. Experience count bonus (0-15 points)
    count_bonus = min(15, len(experience or []) * 4)

    score = round(min(100, coverage_score + years_score +
                       education_score + count_bonus))

    return {
        "score": score,
        "has": has,
        "missing": missing,
        "years_detected": years,
        "education_level": edu_level,
        "experience_entries": len(experience or []),
    }
