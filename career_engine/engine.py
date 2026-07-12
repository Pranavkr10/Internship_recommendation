"""
Career Readiness Engine — orchestrator.

Loads role profiles, optionally derives weights from internship data,
calls all 5 dimension scorers, merges ATS, and produces a unified
readiness report.
"""

import json
import os
import re
from collections import Counter

from .technical import score_technical
from .projects import score_projects
from .experience import score_experience
from .portfolio import score_portfolio
from .interview import score_interview


_PROFILES_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "role_profiles.json"
)


class CareerReadinessEngine:
    """
    Multi-dimensional career readiness assessment engine.

    Usage
    -----
    >>> engine = CareerReadinessEngine()
    >>> report = engine.assess(parsed_resume, ats_data, "machine learning")
    """

    def __init__(self, role_profiles_path=None, internships_df=None):
        """
        Parameters
        ----------
        role_profiles_path : str | None
            Path to role_profiles.json.  Defaults to the bundled file.
        internships_df : pandas.DataFrame | None
            If provided, data-driven skill weights are derived from this
            dataset (columns: title, skills).
        """
        path = role_profiles_path or _PROFILES_PATH
        with open(path, "r", encoding="utf-8") as f:
            self._profiles = json.load(f)

        # Data-driven weight cache: {role_key: {skill: weight}}
        self._derived_weights = {}
        if internships_df is not None:
            self._derive_all_weights(internships_df)

    # ------------------------------------------------------------------
    # Phase 5: auto-derive weights from internship dataset
    # ------------------------------------------------------------------

    def _derive_all_weights(self, df):
        """
        Mine the internship CSV to produce skill-frequency weights
        for every role in the profile.

        Pipeline:
          302 internships → group by title keywords → extract skills
          → count frequency → weight = round(frequency * 10)
        """
        if df is None or df.empty:
            return

        # Normalise columns
        title_col = "title" if "title" in df.columns else None
        skills_col = "skills" if "skills" in df.columns else None
        if not title_col or not skills_col:
            return

        for role_key, profile in self._profiles.items():
            aliases = [role_key] + profile.get("aliases", [])
            # Find internships matching this role
            mask = df[title_col].str.lower().apply(
                lambda t: any(a in str(t).lower() for a in aliases)
            )
            subset = df[mask]
            if subset.empty:
                continue

            # Count skill frequency across matching internships
            skill_counter = Counter()
            for skills_str in subset[skills_col].dropna():
                raw_skills = re.split(r"[,|/]", str(skills_str).lower())
                for s in raw_skills:
                    s = s.strip()
                    if s and len(s) > 1:
                        skill_counter[s] += 1

            if not skill_counter:
                continue

            total = len(subset)
            weights = {}
            for skill, count in skill_counter.items():
                frequency = count / total
                # Weight 1-10 based on frequency
                weights[skill] = max(1, min(10, round(frequency * 10)))

            self._derived_weights[role_key] = weights

    # ------------------------------------------------------------------
    # Role resolution
    # ------------------------------------------------------------------

    def _resolve_role(self, role):
        """Match a user-provided role string to a profile key."""
        role_lower = role.lower().strip()

        # Exact match
        if role_lower in self._profiles:
            return role_lower

        # Alias match
        for key, profile in self._profiles.items():
            aliases = profile.get("aliases", [])
            if role_lower in [a.lower() for a in aliases]:
                return key
            # Substring match
            if any(a in role_lower or role_lower in a
                   for a in [key] + aliases):
                return key

        return "general"

    # ------------------------------------------------------------------
    # Career level prediction
    # ------------------------------------------------------------------

    @staticmethod
    def _predict_career_level(overall, technical, projects,
                              experience_data):
        """
        Predict current career stage and suitable roles.
        """
        years = experience_data.get("years_detected", 0)
        has_internship = "internship" in experience_data.get("has", [])

        # Determine current level
        if years >= 5 or overall >= 85:
            current = "mid-senior"
        elif years >= 2 or (overall >= 65 and has_internship):
            current = "junior"
        elif has_internship or overall >= 45:
            current = "intern-ready"
        else:
            current = "student"

        # Suitable roles
        level_roles = {
            "student": {
                "suitable": ["Intern", "Trainee", "Campus Hire"],
                "not_ready": ["Junior Engineer", "Mid-level", "Senior"],
            },
            "intern-ready": {
                "suitable": ["Intern", "Junior Engineer", "Associate"],
                "not_ready": ["Mid-level", "Senior", "Lead"],
            },
            "junior": {
                "suitable": ["Junior Engineer", "Associate",
                             "Entry-level Full-time"],
                "not_ready": ["Senior", "Lead", "Architect"],
            },
            "mid-senior": {
                "suitable": ["Mid-level Engineer", "Senior", "Lead"],
                "not_ready": ["VP", "Director", "CTO"],
            },
        }

        roles = level_roles.get(current, level_roles["student"])

        # Hiring probability heuristic
        # Base: overall score.  Bonus for experience, projects, portfolio.
        prob = min(95, overall
                   + (10 if has_internship else 0)
                   + min(10, projects * 2))
        prob = max(5, prob)

        return {
            "current": current,
            "suitable_roles": roles["suitable"],
            "not_ready_for": roles["not_ready"],
            "hiring_probability": prob,
        }

    # ------------------------------------------------------------------
    # Main assessment
    # ------------------------------------------------------------------

    def assess(self, parsed_resume, ats_data, role):
        """
        Run all 5 dimension scorers + ATS, produce a readiness report.

        Parameters
        ----------
        parsed_resume : dict
            Output of ``extractStructuredResumeData()`` from resume_parser.
            Keys: skills, skills_detailed, skill_categories, experience,
                  education, projects, skill_gaps, raw_text
        ats_data : dict
            Output of ``scoreResumeAts()``.
            Keys: ats_score, grade, improvements
        role : str
            Target role string (e.g. "machine learning", "web development").

        Returns
        -------
        dict — full readiness report.
        """
        role_key = self._resolve_role(role)
        profile = self._profiles.get(role_key, self._profiles["general"])
        weights = self._derived_weights.get(role_key)

        # Extract fields from parsed_resume with safe defaults
        skills = parsed_resume.get("skills", [])
        skills_detailed = parsed_resume.get("skills_detailed", [])
        skill_categories = parsed_resume.get("skill_categories", {})
        projects_list = parsed_resume.get("projects", [])
        experience_list = parsed_resume.get("experience", [])
        education_list = parsed_resume.get("education", [])
        raw_text = parsed_resume.get("raw_text", "")

        # --- Run all 5 scorers ---

        tech = score_technical(
            skills, skills_detailed, projects_list, experience_list,
            raw_text, profile, skill_weights=weights,
        )

        proj = score_projects(projects_list, profile)

        exp = score_experience(
            experience_list, education_list, raw_text, profile,
        )

        port = score_portfolio(raw_text)

        intv = score_interview(
            skills, skill_categories, projects_list,
            experience_list, raw_text,
        )

        # --- Merge ATS as 6th dimension ---
        ats_score = ats_data.get("ats_score", 0) if ats_data else 0
        ats_dimension = {
            "score": round(ats_score),
            "grade": ats_data.get("grade", "N/A") if ats_data else "N/A",
            "improvements": (ats_data.get("improvements", [])
                             if ats_data else []),
        }

        # --- Weighted overall score ---
        # Technical has highest weight since it drives hiring decisions
        dimension_weights = {
            "technical": 0.30,
            "projects": 0.25,
            "experience": 0.15,
            "portfolio": 0.10,
            "interview": 0.10,
            "ats": 0.10,
        }

        overall = round(
            tech["score"] * dimension_weights["technical"]
            + proj["score"] * dimension_weights["projects"]
            + exp["score"] * dimension_weights["experience"]
            + port["score"] * dimension_weights["portfolio"]
            + intv["score"] * dimension_weights["interview"]
            + ats_dimension["score"] * dimension_weights["ats"]
        )

        # --- Priority order (weakest first) ---
        dimension_scores = {
            "technical": tech["score"],
            "projects": proj["score"],
            "experience": exp["score"],
            "portfolio": port["score"],
            "interview": intv["score"],
            "ats": ats_dimension["score"],
        }
        priority_order = sorted(dimension_scores,
                                key=dimension_scores.get)

        # --- Career level ---
        career_level = self._predict_career_level(
            overall, tech["score"], proj["score"], exp,
        )

        return {
            "overall_score": overall,
            "role": role_key,
            "dimensions": {
                "technical": tech,
                "projects": proj,
                "experience": exp,
                "portfolio": port,
                "interview": intv,
                "ats": ats_dimension,
            },
            "career_level": career_level,
            "priority_order": priority_order,
        }

    # ------------------------------------------------------------------
    # Utility: list available roles
    # ------------------------------------------------------------------

    def available_roles(self):
        """Return all role keys and their aliases."""
        result = {}
        for key, profile in self._profiles.items():
            result[key] = profile.get("aliases", [])
        return result
