"""
career_engine — Multi-dimensional Career Readiness Assessment.

Public API
----------
    CareerReadinessEngine   Orchestrates all dimension scorers.
    RoadmapGenerator        Consumes readiness reports → staged plans.

Quick start
-----------
    >>> from career_engine import CareerReadinessEngine, RoadmapGenerator
    >>> engine = CareerReadinessEngine()
    >>> report = engine.assess(parsed_resume, ats_data, "machine learning")
    >>> gen = RoadmapGenerator()
    >>> roadmap = gen.generate(report, "machine learning")
"""

from .engine import CareerReadinessEngine
from .roadmap_generator import RoadmapGenerator

__all__ = ["CareerReadinessEngine", "RoadmapGenerator"]
