"""
Technical skill scoring module.

Evaluates a candidate's technical skills against a role profile,
with evidence-based proficiency detection and weighted scoring.
"""

import re


def _find_evidence(skill_name, projects, experience, raw_text):
    """Scan projects and experience for mentions of a skill."""
    evidence = []
    skill_lower = skill_name.lower()

    for proj in (projects or []):
        if skill_lower in proj.lower():
            evidence.append(f"Project: {proj[:80]}")

    for exp in (experience or []):
        if skill_lower in exp.lower():
            evidence.append(f"Experience: {exp[:80]}")

    # Also check raw text for broader context (limit to first match)
    if raw_text and skill_lower in raw_text.lower():
        # Find the sentence containing the skill
        sentences = raw_text.split(".")
        for sent in sentences:
            if skill_lower in sent.lower() and len(sent.strip()) > 20:
                clean = sent.strip()[:100]
                if clean not in [e.replace("Context: ", "") for e in evidence]:
                    evidence.append(f"Context: {clean}")
                break

    return evidence[:5]  # cap at 5 pieces of evidence


def _detect_proficiency(skill_name, evidence, confidence_from_parser):
    """
    Determine skill level based on evidence quantity and parser confidence.

    Advanced:     2+ evidence pieces AND confidence >= 0.8
    Intermediate: 1 evidence piece OR confidence >= 0.5
    Beginner:     skill found but no strong evidence
    """
    evidence_count = len(evidence)

    if evidence_count >= 2 and confidence_from_parser >= 0.8:
        return "advanced", min(0.95, 0.7 + evidence_count * 0.1)
    elif evidence_count >= 1 or confidence_from_parser >= 0.5:
        return "intermediate", min(0.85, 0.4 + evidence_count * 0.15)
    else:
        return "beginner", max(0.2, confidence_from_parser)


def score_technical(skills, skills_detailed, projects, experience,
                    raw_text, role_profile, skill_weights=None):
    """
    Score technical readiness against a role profile.

    Parameters
    ----------
    skills : list[str]
        Flat list of skill names from the resume parser.
    skills_detailed : list[dict]
        List of {"skill": str, "category": str, "confidence": float}.
    projects : list[str]
        Extracted project descriptions.
    experience : list[str]
        Extracted experience strings.
    raw_text : str
        Full resume text for evidence mining.
    role_profile : dict
        Role profile from role_profiles.json.
    skill_weights : dict | None
        Data-driven weights {"skill_name": weight} from internship mining.
        Falls back to equal weighting if None.

    Returns
    -------
    dict with keys: score, skills, acquired, missing
    """
    required = role_profile.get("required_skills", [])
    nice_to_have = role_profile.get("nice_to_have", [])

    # Build a lookup from detailed parser output
    parser_lookup = {}
    for sd in (skills_detailed or []):
        parser_lookup[sd["skill"].lower()] = sd.get("confidence", 0.5)

    skills_lower = {s.lower() for s in (skills or [])}

    # Assign weights: data-driven > position-based default
    def get_weight(skill_name, is_required, position):
        if skill_weights and skill_name.lower() in skill_weights:
            return skill_weights[skill_name.lower()]
        # Fallback: required skills get higher base weight, decreasing by position
        if is_required:
            return max(4, 10 - position)
        return max(1, 5 - position)

    # Evaluate each skill
    skill_results = {}
    acquired = []
    missing = []
    total_weight = 0
    acquired_weight = 0

    all_skills = [(s, True, i) for i, s in enumerate(required)] + \
                 [(s, False, i) for i, s in enumerate(nice_to_have)]

    for skill_name, is_required, position in all_skills:
        weight = get_weight(skill_name, is_required, position)
        total_weight += weight
        found = skill_name.lower() in skills_lower

        # Fuzzy match: check if any user skill contains this skill or vice versa
        if not found:
            for user_skill in skills_lower:
                if (skill_name.lower() in user_skill or
                        user_skill in skill_name.lower()):
                    found = True
                    break

        if found:
            confidence = parser_lookup.get(skill_name.lower(), 0.5)
            evidence = _find_evidence(skill_name, projects, experience, raw_text)
            level, adj_confidence = _detect_proficiency(
                skill_name, evidence, confidence
            )
            acquired_weight += weight
            acquired.append(skill_name)
            skill_results[skill_name] = {
                "found": True,
                "level": level,
                "confidence": round(adj_confidence, 2),
                "weight": weight,
                "required": is_required,
                "evidence": evidence,
            }
        else:
            missing.append({"name": skill_name, "weight": weight,
                            "required": is_required})
            skill_results[skill_name] = {
                "found": False,
                "level": "not_found",
                "confidence": 0,
                "weight": weight,
                "required": is_required,
                "evidence": [],
            }

    score = round((acquired_weight / total_weight) * 100) if total_weight else 0

    # Sort missing by weight descending (highest priority gaps first)
    missing.sort(key=lambda x: x["weight"], reverse=True)

    return {
        "score": score,
        "skills": skill_results,
        "acquired": acquired,
        "missing": missing,
    }
