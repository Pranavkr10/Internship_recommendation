"""
Project complexity analysis module.

Analyzes individual projects for complexity rather than just counting them,
and compares coverage against role expectations.
"""

import re


# Complexity scores for different signal keywords
_COMPLEXITY_SIGNALS = {
    # High complexity (15-25 points each)
    "deployment": 20, "production": 20, "real-time": 20,
    "api": 15, "docker": 18, "cloud": 18,
    "microservice": 22, "distributed": 22, "kubernetes": 20,
    "ci/cd": 18, "authentication": 15, "payment": 20,
    "transfer learning": 18, "fine-tuning": 18, "gan": 20,
    "transformer": 20, "pipeline": 15, "streaming": 18,
    "websocket": 15, "full stack": 18, "full-stack": 18,
    "penetration test": 20, "exploit": 20, "reverse engineering": 22,

    # Medium complexity (8-14 points each)
    "machine learning": 12, "deep learning": 14,
    "classification": 10, "regression": 8, "cnn": 12, "rnn": 12,
    "lstm": 12, "nlp": 12, "object detection": 14,
    "sentiment": 10, "scraping": 8, "web scraping": 8,
    "crud": 8, "rest": 10, "database": 8,
    "responsive": 8, "dashboard": 10, "visualization": 8,
    "react": 10, "flask": 10, "django": 12,
    "neural network": 14, "opencv": 12, "computer vision": 14,
    "vulnerability": 10, "ctf": 10, "firewall": 8, "network": 8,

    # Low complexity (2-7 points each)
    "analysis": 5, "eda": 5, "reporting": 4,
    "automation": 6, "script": 4, "testing": 6,
    "calculator": 2, "converter": 2, "todo": 3,
    "basic": 1, "tutorial": 1, "hello world": 1,
    "static page": 3, "landing page": 4,
}


def _analyze_single_project(project_text):
    """
    Analyze a single project for complexity signals.

    Returns (complexity_score, matched_signals).
    """
    if not project_text:
        return 0, []

    text_lower = project_text.lower()
    signals = []
    total = 0

    for keyword, points in _COMPLEXITY_SIGNALS.items():
        if keyword in text_lower:
            signals.append(keyword)
            total += points

    # Cap individual project score at 100
    return min(100, total), signals


def _match_project_types(projects, expected_projects):
    """
    Check how many expected project types are covered by actual projects.
    Uses substring matching.
    """
    if not expected_projects:
        return [], expected_projects or []

    matched = []
    missing = []

    for expected in expected_projects:
        found = False
        for proj in (projects or []):
            if expected.lower() in proj.lower():
                found = True
                break
            # Also check if any word from expected appears in the project
            expected_words = expected.lower().split()
            if any(w in proj.lower() for w in expected_words if len(w) > 3):
                found = True
                break
        if found:
            matched.append(expected)
        else:
            missing.append(expected)

    return matched, missing


def score_projects(projects, role_profile):
    """
    Score project quality and coverage against a role profile.

    Parameters
    ----------
    projects : list[str]
        Extracted project descriptions from resume.
    role_profile : dict
        Role profile with expected_projects and project_complexity_keywords.

    Returns
    -------
    dict with keys: score, projects, missing_types, total_complexity
    """
    expected = role_profile.get("expected_projects", [])

    if not projects:
        return {
            "score": 0,
            "projects": [],
            "matched_types": [],
            "missing_types": expected,
            "total_complexity": 0,
            "avg_complexity": 0,
        }

    # Analyze each project
    analyzed = []
    total_complexity = 0

    for proj_text in projects:
        complexity, signals = _analyze_single_project(proj_text)
        total_complexity += complexity
        analyzed.append({
            "name": proj_text[:100].strip(),
            "complexity": complexity,
            "signals": signals[:5],
        })

    # Sort by complexity descending
    analyzed.sort(key=lambda x: x["complexity"], reverse=True)

    # Match against expected project types
    matched_types, missing_types = _match_project_types(projects, expected)

    # Score components:
    # 1. Project complexity (0-50 points) — based on total/avg complexity
    avg_complexity = total_complexity / len(projects) if projects else 0
    complexity_score = min(50, avg_complexity * 1.5)

    # 2. Type coverage (0-30 points) — how many expected types are covered
    type_coverage = (len(matched_types) / len(expected) * 30) if expected else 15

    # 3. Project count bonus (0-20 points)
    count_bonus = min(20, len(projects) * 5)

    score = round(min(100, complexity_score + type_coverage + count_bonus))

    return {
        "score": score,
        "projects": analyzed,
        "matched_types": matched_types,
        "missing_types": missing_types,
        "total_complexity": total_complexity,
        "avg_complexity": round(avg_complexity, 1),
    }
