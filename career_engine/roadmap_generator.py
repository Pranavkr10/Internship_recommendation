"""
Roadmap Generator — consumes a readiness report, produces staged plans.

This module never touches the resume.  It only reads the structured
readiness JSON produced by CareerReadinessEngine.assess().
"""

import os
import json

# Progressive learning paths for common skills
_PROGRESSIVE_PATHS = {
    "sql": ["Basic queries & SELECT", "JOINs & subqueries",
            "Window functions", "CTEs & recursive queries",
            "Query optimization & indexing"],
    "python": ["Core syntax & data types", "Functions & OOP",
               "File I/O & error handling", "Decorators & generators",
               "Design patterns & testing", "Async programming & packaging"],
    "pandas": ["Series & DataFrames", "Filtering & groupby",
               "Merge & join", "Pivot tables",
               "Performance optimization"],
    "tensorflow": ["Tensors & basic ops", "Sequential models",
                   "Custom training loops", "Transfer learning",
                   "Model deployment & TF Serving"],
    "pytorch": ["Tensors & autograd", "Neural network module",
                "Custom datasets & dataloaders", "Transfer learning",
                "ONNX export & deployment"],
    "react": ["JSX & components", "State & props",
              "Hooks (useState, useEffect)", "Context & reducers",
              "React Router & API integration",
              "Performance optimization & testing"],
    "docker": ["Dockerfile basics", "Images & containers",
               "Docker Compose", "Networking & volumes",
               "Multi-stage builds & CI/CD"],
    "git": ["Init, add, commit", "Branching & merging",
            "Rebase & cherry-pick", "Collaboration workflows",
            "CI/CD integration"],
    "javascript": ["Variables, types & functions", "DOM manipulation",
                   "Async/await & promises", "ES6+ features",
                   "Module systems & bundlers", "Testing"],
    "machine learning": ["Supervised vs unsupervised", "Linear/logistic regression",
                         "Decision trees & ensembles", "Model evaluation & tuning",
                         "Feature engineering", "Pipeline & deployment"],
    "algorithms": ["Big-O notation", "Arrays & strings",
                   "Linked lists & stacks", "Trees & graphs",
                   "Dynamic programming", "System design basics"],
    "data structures": ["Arrays & hash maps", "Stacks & queues",
                        "Trees & BSTs", "Graphs & traversals",
                        "Heaps & tries"],
    "networking": ["OSI model & TCP/IP", "DNS & HTTP",
                   "Firewalls & VPNs", "Subnetting",
                   "Network security"],
    "linux": ["File system & navigation", "User management",
              "Shell scripting (bash)", "Process management",
              "Cron jobs & system services"],
    "statistics": ["Descriptive statistics", "Probability distributions",
                   "Hypothesis testing", "Regression analysis",
                   "Bayesian thinking"],
}

# Advanced topics for skills already mastered
_ADVANCED_TOPICS = {
    "python": ["Design patterns", "Async/await & concurrency",
               "Type hints & mypy", "Testing (pytest)", "Packaging & PyPI"],
    "javascript": ["TypeScript", "Web Workers", "Service Workers",
                   "Performance profiling", "Micro-frontends"],
    "react": ["Server components", "Suspense & concurrent mode",
              "Custom hooks library", "Storybook", "E2E testing"],
    "sql": ["Query plan analysis", "Partitioning & sharding",
            "Stored procedures", "Database replication"],
    "machine learning": ["MLOps & experiment tracking", "Model monitoring",
                         "A/B testing", "Distributed training",
                         "Research paper reading"],
    "docker": ["Kubernetes basics", "Helm charts",
               "Container security", "Service mesh"],
}


def _get_progressive_steps(skill_name, current_level):
    """
    Return progressive steps for a skill, skipping content
    below the current level.
    """
    path = _PROGRESSIVE_PATHS.get(skill_name.lower(), [])
    if not path:
        # Fallback: generic learning path
        return [f"Learn {skill_name} fundamentals",
                f"Build a small project using {skill_name}",
                f"Apply {skill_name} in a real-world context"]

    if current_level == "intermediate":
        # Skip first ~40% of the path
        skip = max(1, len(path) // 3)
        return path[skip:]
    elif current_level == "advanced":
        # Return advanced topics if available
        advanced = _ADVANCED_TOPICS.get(skill_name.lower(), [])
        if advanced:
            return advanced
        # Else return the last items in the progressive path
        return path[-2:] if len(path) > 2 else path

    return path  # beginner or not_found → full path


def _estimate_weeks(items):
    """Estimate weeks to complete a set of roadmap items."""
    if not items:
        return 0
    # Rough heuristic: 1-2 weeks per skill, 2-3 weeks per project
    skill_count = sum(1 for i in items if i.get("type") == "skill")
    project_count = sum(1 for i in items if i.get("type") == "project")
    other_count = len(items) - skill_count - project_count
    return max(1, skill_count * 1.5 + project_count * 2.5 + other_count)


class RoadmapGenerator:
    """
    Generates a personalized, staged roadmap from a readiness report.

    Usage
    -----
    >>> gen = RoadmapGenerator()
    >>> roadmap = gen.generate(readiness_report, "machine learning")
    """

    def __init__(self, static_roadmaps=None):
        """
        Parameters
        ----------
        static_roadmaps : dict | None
            The existing ROADMAPS dict from roadmap.py, used to pull
            curated resources.  If None, resources section is omitted.
        """
        self._static_roadmaps = static_roadmaps

    def generate(self, readiness_report, role):
        """
        Produce a staged roadmap from a readiness report.

        Parameters
        ----------
        readiness_report : dict
            Output of ``CareerReadinessEngine.assess()``.
        role : str
            Target role string.

        Returns
        -------
        dict with keys: stages, skipped, career_level, resources, readiness
        """
        dims = readiness_report.get("dimensions", {})
        priority = readiness_report.get("priority_order", [])
        tech = dims.get("technical", {})
        proj = dims.get("projects", {})
        exp = dims.get("experience", {})
        port = dims.get("portfolio", {})
        intv = dims.get("interview", {})

        stages = []
        skipped = []
        stage_num = 0

        # ── Stage: Critical Technical Gaps ──
        missing_skills = tech.get("missing", [])
        critical_missing = [m for m in missing_skills if m.get("required")]
        if critical_missing:
            stage_num += 1
            items = []
            for m in critical_missing[:6]:  # cap at 6 per stage
                steps = _get_progressive_steps(m["name"], "not_found")
                items.append({
                    "type": "skill",
                    "name": m["name"],
                    "current_level": "not_found",
                    "action": f"Learn {m['name']}",
                    "progressive_steps": steps,
                    "reason": (f"Required skill (weight {m['weight']}/10), "
                               "not found in resume"),
                })
            stages.append({
                "priority": stage_num,
                "title": "Fill Critical Skill Gaps",
                "estimated_weeks": round(_estimate_weeks(items)),
                "items": items,
            })

        # ── Stage: Build Missing Projects ──
        missing_project_types = proj.get("missing_types", [])
        if missing_project_types:
            stage_num += 1
            items = []
            for pt in missing_project_types[:4]:
                items.append({
                    "type": "project",
                    "name": f"{pt.title()} Project",
                    "current_level": "not_started",
                    "action": (f"Build a {pt} project → upload to GitHub "
                               "→ deploy publicly"),
                    "progressive_steps": [
                        f"Plan the {pt} project scope",
                        "Implement core functionality",
                        "Add documentation & README",
                        "Deploy and share publicly",
                    ],
                    "reason": f"No {pt} project found in resume",
                })
            stages.append({
                "priority": stage_num,
                "title": "Build Portfolio Projects",
                "estimated_weeks": round(_estimate_weeks(items)),
                "items": items,
            })

        # ── Stage: Gain Experience ──
        missing_exp = exp.get("missing", [])
        if missing_exp:
            stage_num += 1
            items = []
            for me in missing_exp[:3]:
                actions = {
                    "internship": "Apply to 10+ internships in your target domain",
                    "research": "Reach out to professors or join a research lab",
                    "open source": "Find beginner-friendly issues on GitHub and submit PRs",
                    "freelance": "Take on a small freelance project to build real-world experience",
                    "hackathon": "Participate in an upcoming hackathon or coding competition",
                    "kaggle": "Complete a Kaggle competition and publish your notebook",
                }
                items.append({
                    "type": "experience",
                    "name": me.title(),
                    "current_level": "not_found",
                    "action": actions.get(me, f"Seek {me} opportunities"),
                    "progressive_steps": [],
                    "reason": f"No {me} experience detected in resume",
                })
            stages.append({
                "priority": stage_num,
                "title": "Gain Real-World Experience",
                "estimated_weeks": round(_estimate_weeks(items)),
                "items": items,
            })

        # ── Stage: Strengthen Portfolio ──
        port_missing = port.get("missing", [])
        if port_missing and port.get("score", 100) < 60:
            stage_num += 1
            items = []
            for pm in port_missing[:4]:
                actions = {
                    "GitHub Profile": "Create/update GitHub with pinned repos and README",
                    "LinkedIn Profile": "Complete LinkedIn with skills, projects, and endorsements",
                    "Portfolio Website": "Build a personal portfolio site and deploy it",
                    "Deployed Project": "Deploy at least one project to a public URL",
                    "Research Paper": "Write and publish a technical paper or blog post",
                    "Technical Blog": "Start a blog on Medium, Dev.to, or Hashnode",
                    "Open Source Contribution": "Contribute to an open source project",
                }
                items.append({
                    "type": "portfolio",
                    "name": pm,
                    "current_level": "not_found",
                    "action": actions.get(pm, f"Create {pm}"),
                    "progressive_steps": [],
                    "reason": f"{pm} not detected in resume",
                })
            stages.append({
                "priority": stage_num,
                "title": "Build Online Presence",
                "estimated_weeks": round(_estimate_weeks(items)),
                "items": items,
            })

        # ── Stage: Interview Preparation ──
        intv_gaps = intv.get("gaps", [])
        if intv_gaps and intv.get("score", 100) < 60:
            stage_num += 1
            items = []
            for gap in intv_gaps:
                steps_map = {
                    "Data Structures & Algorithms": [
                        "Complete LeetCode Easy (50 problems)",
                        "Advance to Medium difficulty",
                        "Practice timed mock interviews",
                    ],
                    "System Design": [
                        "Read System Design Primer",
                        "Practice designing 3 systems (URL shortener, chat, feed)",
                        "Mock system design interviews",
                    ],
                    "Communication & Leadership": [
                        "Prepare STAR-format stories for behavioral questions",
                        "Practice explaining projects in 2 minutes",
                        "Do mock interviews with peers",
                    ],
                    "Competitive Programming": [
                        "Join a CP platform (LeetCode/Codeforces)",
                        "Solve 3 problems per week",
                        "Participate in weekly contests",
                    ],
                }
                items.append({
                    "type": "interview",
                    "name": gap,
                    "current_level": "gap",
                    "action": f"Improve {gap}",
                    "progressive_steps": steps_map.get(gap, []),
                    "reason": f"Weak interview area: {gap}",
                })
            stages.append({
                "priority": stage_num,
                "title": "Interview Preparation",
                "estimated_weeks": round(_estimate_weeks(items)),
                "items": items,
            })

        # ── Stage: Nice-to-have Skills ──
        nice_missing = [m for m in missing_skills if not m.get("required")]
        if nice_missing and len(stages) < 6:
            stage_num += 1
            items = []
            for m in nice_missing[:4]:
                steps = _get_progressive_steps(m["name"], "not_found")
                items.append({
                    "type": "skill",
                    "name": m["name"],
                    "current_level": "not_found",
                    "action": f"Learn {m['name']} (nice to have)",
                    "progressive_steps": steps,
                    "reason": f"Nice-to-have skill (weight {m['weight']}/10)",
                })
            stages.append({
                "priority": stage_num,
                "title": "Bonus Skills (Nice to Have)",
                "estimated_weeks": round(_estimate_weeks(items)),
                "items": items,
            })

        # ── Collect skipped (mastered) skills ──
        for skill_name, info in tech.get("skills", {}).items():
            if info.get("level") == "advanced":
                skipped.append({
                    "skill": skill_name,
                    "reason": (f"Advanced proficiency "
                               f"({len(info.get('evidence', []))} evidence)"),
                })

        # ── Pull static resources ──
        resources = []
        if self._static_roadmaps:
            role_key = readiness_report.get("role", "general")
            static = self._static_roadmaps.get(
                role_key, self._static_roadmaps.get("general", {})
            )
            resources = static.get("resources", [])

        return {
            "readiness": {
                "overall_score": readiness_report.get("overall_score", 0),
                "dimensions": {
                    k: v.get("score", 0)
                    for k, v in dims.items()
                },
            },
            "stages": stages,
            "skipped": skipped,
            "career_level": readiness_report.get("career_level", {}),
            "resources": resources,
            "total_estimated_weeks": sum(
                s.get("estimated_weeks", 0) for s in stages
            ),
        }
