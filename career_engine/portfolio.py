"""
Portfolio detection module.

Scans resume text for indicators of professional online presence:
GitHub, LinkedIn, deployed projects, research papers, hackathons, etc.
"""

import re


# Portfolio indicators with their point values and detection patterns
_PORTFOLIO_INDICATORS = {
    "github": {
        "patterns": [r"github\.com", r"github\s*:", r"\bgithub\b.*profile"],
        "points": 20,
        "label": "GitHub Profile",
    },
    "linkedin": {
        "patterns": [r"linkedin\.com", r"linkedin\s*:", r"\blinkedin\b.*profile"],
        "points": 15,
        "label": "LinkedIn Profile",
    },
    "portfolio_website": {
        "patterns": [
            r"portfolio\s*:", r"portfolio\..*\.(com|io|dev|me)",
            r"personal\s*website", r"\.(com|io|dev|me|app)/",
            r"my\s*website",
        ],
        "points": 18,
        "label": "Portfolio Website",
    },
    "deployment": {
        "patterns": [
            r"heroku", r"netlify", r"vercel", r"streamlit",
            r"render\.com", r"railway", r"fly\.io",
            r"deployed\s*(on|to|at)", r"live\s*(at|demo|url|link)",
            r"hosted\s*(on|at)",
        ],
        "points": 18,
        "label": "Deployed Project",
    },
    "research_paper": {
        "patterns": [
            r"arxiv", r"\bieee\b", r"springer", r"acm\s*digital",
            r"published\s*(paper|research|in)", r"research\s*paper",
            r"conference\s*paper", r"journal",
        ],
        "points": 20,
        "label": "Research Paper",
    },
    "hackathon": {
        "patterns": [
            r"hackathon", r"coding\s*competition",
            r"won\s*(first|second|third|1st|2nd|3rd)",
            r"finalist", r"winner",
        ],
        "points": 12,
        "label": "Hackathon/Competition",
    },
    "open_source": {
        "patterns": [
            r"open.?source\s*contribut", r"pull\s*request",
            r"contributor", r"maintainer",
        ],
        "points": 15,
        "label": "Open Source Contribution",
    },
    "app_store": {
        "patterns": [
            r"play\s*store", r"app\s*store", r"google\s*play",
            r"apple\s*store", r"published\s*app",
        ],
        "points": 18,
        "label": "Published App",
    },
    "blog": {
        "patterns": [
            r"blog", r"medium\.com", r"dev\.to",
            r"hashnode", r"technical\s*writ",
        ],
        "points": 10,
        "label": "Technical Blog",
    },
}


def score_portfolio(raw_text):
    """
    Scan resume text for portfolio indicators.

    Parameters
    ----------
    raw_text : str
        Full resume text to scan.

    Returns
    -------
    dict with keys: score, found, missing, details
    """
    if not raw_text:
        return {
            "score": 0,
            "found": {},
            "missing": [v["label"] for v in _PORTFOLIO_INDICATORS.values()],
            "details": [],
        }

    text_lower = raw_text.lower()
    found = {}
    missing = []
    details = []
    total_points = 0
    max_points = sum(v["points"] for v in _PORTFOLIO_INDICATORS.values())

    for key, indicator in _PORTFOLIO_INDICATORS.items():
        detected = False
        for pattern in indicator["patterns"]:
            if re.search(pattern, text_lower):
                detected = True
                break

        if detected:
            found[key] = True
            total_points += indicator["points"]
            details.append({
                "indicator": indicator["label"],
                "present": True,
                "points": indicator["points"],
            })
        else:
            found[key] = False
            missing.append(indicator["label"])
            details.append({
                "indicator": indicator["label"],
                "present": False,
                "points": 0,
            })

    score = round((total_points / max_points) * 100) if max_points else 0

    return {
        "score": score,
        "found": found,
        "missing": missing,
        "details": details,
    }
