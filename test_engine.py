from career_engine import CareerReadinessEngine, RoadmapGenerator
import json

engine = CareerReadinessEngine()

parsed = {
    "skills": ["python", "numpy", "opencv", "flask", "git"],
    "skills_detailed": [
        {"skill": "python", "category": "programming", "confidence": 0.9},
        {"skill": "numpy", "category": "data_science", "confidence": 0.9},
        {"skill": "opencv", "category": "data_science", "confidence": 0.9},
        {"skill": "flask", "category": "web_dev", "confidence": 0.9},
        {"skill": "git", "category": "cloud_devops", "confidence": 0.9},
    ],
    "skill_categories": {"programming": ["python"], "data_science": ["numpy","opencv"]},
    "experience": ["intern at XYZ Corp"],
    "education": ["BTech Computer Science from ABC University"],
    "projects": ["Vehicle Detection using ANPR with OpenCV and Python", "Chatbot using Flask and NLP"],
    "raw_text": "Skills: Python, NumPy, OpenCV, Flask, Git. Projects: Vehicle Detection using ANPR. Chatbot using Flask. github.com/student123. Intern at XYZ Corp.",
}

ats = {"ats_score": 72, "grade": "B", "improvements": ["Add more action verbs"]}

report = engine.assess(parsed, ats, "machine learning")
print("Overall:", report["overall_score"])
print("Dimensions:")
for k, v in report["dimensions"].items():
    score = v.get("score", v) if isinstance(v, dict) else v
    print("  %s: %s" % (k, score))
print("Career:", report["career_level"]["current"])
print("Priority:", report["priority_order"])
print()

gen = RoadmapGenerator()
roadmap = gen.generate(report, "machine learning")
print("Stages:", len(roadmap["stages"]))
for s in roadmap["stages"]:
    print("  Stage %d: %s (%dw, %d items)" % (s["priority"], s["title"], s["estimated_weeks"], len(s["items"])))
print("Skipped:", [s["skill"] for s in roadmap["skipped"]])
print("Total weeks:", roadmap["total_estimated_weeks"])
