import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from resume_parser import extractStructuredResumeData, recommendInternship

resume = "I am a skilled software engineer with 3 years of experience. I know ML, Python, and JS. I worked on a machine learning model for sentiment analysis in my projects section."
internships = [
    {"title": "Machine Learning Intern", "description": "Need Python and DL experience. Great if you know how to build sentiment analysis models.", "required_skills": "python, machine learning", "popularity": 80, "rating": 4.5, "company_prestige": 8, "stipend": 5000},
    {"title": "React Frontend Web Developer", "description": "Need JS and React skills. UI design is a plus.", "required_skills": "javascript, react, ui", "popularity": 90, "rating": 4.2, "company_prestige": 7, "stipend": 4000}
]

print("Extracting resume data...")
data = extractStructuredResumeData(resume)
print("Skills found:", data["skills"])
print("Experience:", data["experience"])
print("Projects:", data["projects"])
print("Embeddings loaded:", bool(data["embedding"]))

print("\nRunning Recommendations...")
recs = recommendInternship({"raw_resume": resume}, internships, top_n=2)
for score, intern, explanation in recs:
    print(f"\n--- {intern['title']} (Score: {score:.4f}) ---")
    print(explanation)
