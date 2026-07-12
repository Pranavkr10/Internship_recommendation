"""
Interview readiness scoring module.

Evaluates preparedness for technical interviews by checking for
DSA skills, system design knowledge, competitive programming,
and communication indicators.
"""

import re

# DSA-related skills and keywords
_DSA_KEYWORDS = [
    "algorithms", "data structures", "leetcode", "hackerrank",
    "codeforces", "codechef", "competitive programming",
    "sorting", "searching", "dynamic programming", "graph",
    "tree", "linked list", "stack", "queue", "hash",
    "binary search", "recursion", "backtracking", "greedy",
]

# System design indicators
_SYSTEM_DESIGN_KEYWORDS = [
    "system design", "scalability", "microservice", "distributed",
    "load balancing", "caching", "message queue", "kafka",
    "architecture", "design pattern", "solid principles",
    "high availability", "database design", "api design",
]

# Communication / soft skill indicators
_COMMUNICATION_INDICATORS = [
    "presentation", "published", "blog", "article", "speaker",
    "mentored", "taught", "led", "coordinated", "facilitated",
    "documentation", "technical writing", "collaborated",
    "team lead", "project lead",
]


def score_interview(skills, skill_categories, projects, experience,
                    raw_text=""):
    """
    Score interview readiness based on DSA, system design,
    competitive programming, and communication signals.

    Parameters
    ----------
    skills : list[str]
        Flat list of skill names.
    skill_categories : dict
        Categorized skills from resume parser.
    projects : list[str]
        Extracted project descriptions.
    experience : list[str]
        Extracted experience strings.
    raw_text : str
        Full resume text for scanning.

    Returns
    -------
    dict with keys: score, strengths, gaps, details
    """
    search_text = " ".join(skills or []) + " "
    search_text += " ".join(projects or []) + " "
    search_text += " ".join(experience or []) + " "
    search_text += raw_text or ""
    search_lower = search_text.lower()

    # 1. DSA readiness (0-35 points)
    dsa_found = [kw for kw in _DSA_KEYWORDS if kw in search_lower]
    dsa_score = min(35, len(dsa_found) * 5)

    # 2. System design knowledge (0-25 points)
    sysdesign_found = [kw for kw in _SYSTEM_DESIGN_KEYWORDS
                       if kw in search_lower]
    sysdesign_score = min(25, len(sysdesign_found) * 5)

    # 3. Communication signals (0-20 points)
    comm_found = [kw for kw in _COMMUNICATION_INDICATORS
                  if kw in search_lower]
    comm_score = min(20, len(comm_found) * 4)

    # 4. Competitive programming signals (0-20 points)
    cp_patterns = [
        r"leetcode", r"hackerrank", r"codeforces", r"codechef",
        r"competitive\s*programming", r"icpc", r"codejam",
        r"rating\s*\d+", r"solved\s*\d+\s*problems",
    ]
    cp_found = [p for p in cp_patterns if re.search(p, search_lower)]
    cp_score = min(20, len(cp_found) * 5)

    total_score = min(100, dsa_score + sysdesign_score +
                       comm_score + cp_score)

    # Identify strengths and gaps
    strengths = []
    gaps = []

    if dsa_score >= 15:
        strengths.append("Data Structures & Algorithms")
    else:
        gaps.append("Data Structures & Algorithms")

    if sysdesign_score >= 10:
        strengths.append("System Design")
    else:
        gaps.append("System Design")

    if comm_score >= 8:
        strengths.append("Communication & Leadership")
    else:
        gaps.append("Communication & Leadership")

    if cp_score >= 5:
        strengths.append("Competitive Programming")
    else:
        gaps.append("Competitive Programming")

    return {
        "score": total_score,
        "strengths": strengths,
        "gaps": gaps,
        "details": {
            "dsa": {"score": dsa_score, "found": dsa_found[:5]},
            "system_design": {"score": sysdesign_score,
                              "found": sysdesign_found[:5]},
            "communication": {"score": comm_score,
                              "found": comm_found[:5]},
            "competitive_programming": {"score": cp_score,
                                        "found": len(cp_found)},
        },
    }
