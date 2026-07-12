import hashlib
import json
import requests
import numpy as np
import mysql.connector
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import config

ROADMAPS = {
    "data science": {
        "title": "Data Scientist / Analyst Roadmap",
        "duration": "4–8 months",
        "steps": [
            "Master SQL fundamentals and practice with real datasets",
            "Learn Python data stack: Pandas, NumPy, Matplotlib/Seaborn",
            "Build 2–3 EDA projects with clear insights and visualizations",
            "Get comfortable with dashboard tools (Tableau or Power BI)",
            "Learn basic statistics (hypothesis testing, distributions)",
            "Create portfolio with business insights and storytelling",
            "Apply to 20+ roles, focusing on industries matching your projects"
        ],
        "resources": [
            {"name": "Kaggle Datasets", "url": "https://www.kaggle.com/datasets", "type": "Practice"},
            {"name": "Google Data Analytics Certificate (Coursera)", "url": "https://www.coursera.org/professional-certificates/google-data-analytics", "type": "Course"},
            {"name": "Mode SQL Tutorial", "url": "https://mode.com/sql-tutorial/", "type": "SQL"},
            {"name": "Tableau Public", "url": "https://public.tableau.com/", "type": "Portfolio"},
            {"name": "Coursera: Python for Everybody", "url": "https://www.coursera.org/specializations/python", "type": "Python"}
        ]
    },
    "machine learning": {
        "title": "Machine Learning Engineer / ML Scientist Roadmap",
        "duration": "6–12 months",
        "steps": [
            "Solidify Python programming and algorithms",
            "Learn scikit-learn end-to-end (data prep → model → evaluation)",
            "Build 3 ML projects (classification, regression, clustering)",
            "Deep dive into deep learning with TensorFlow/PyTorch",
            "Deploy a model using Flask/FastAPI or cloud (AWS SageMaker, GCP AI Platform)",
            "Master MLOps basics: versioning, CI/CD, monitoring",
            "Contribute to open source or publish on GitHub",
            "Prepare for coding interviews (LeetCode) and ML system design"
        ],
        "resources": [
            {"name": "Coursera: Andrew Ng ML Specialization", "url": "https://www.coursera.org/specializations/machine-learning-introduction", "type": "Course"},
            {"name": "Fast.ai Practical Deep Learning", "url": "https://course.fast.ai/", "type": "Course"},
            {"name": "MLOps Zoomcamp", "url": "https://github.com/DataTalksClub/mlops-zoomcamp", "type": "Course"},
            {"name": "Hugging Face NLP Course", "url": "https://huggingface.co/learn/nlp-course", "type": "NLP"},
            {"name": "Kaggle Competitions", "url": "https://www.kaggle.com/competitions", "type": "Practice"}
        ]
    },
    "web development": {
        "title": "Full-Stack Web Developer Roadmap",
        "duration": "5–9 months",
        "steps": [
            "HTML/CSS/JavaScript fundamentals (build 5 small UI projects)",
            "Learn React.js with state management (Redux/Context)",
            "Build a full-stack project (MERN or similar) with authentication",
            "Master backend development (Node.js/Express or Python/Django)",
            "Database design (SQL & NoSQL) and optimization",
            "Learn deployment (Docker, AWS/GCP, CI/CD pipelines)",
            "Practice system design for web applications",
            "Create portfolio with 3+ deployed projects"
        ],
        "resources": [
            {"name": "The Odin Project", "url": "https://www.theodinproject.com/", "type": "Full Course"},
            {"name": "Full Stack Open (University of Helsinki)", "url": "https://fullstackopen.com/en/", "type": "Course"},
            {"name": "freeCodeCamp Certifications", "url": "https://www.freecodecamp.org/learn/", "type": "Certification"},
            {"name": "Frontend Mentor", "url": "https://www.frontendmentor.io/", "type": "Practice"},
            {"name": "MDN Web Docs", "url": "https://developer.mozilla.org/", "type": "Reference"}
        ]
    },
    "cybersecurity": {
        "title": "Cybersecurity Analyst / Pentester Roadmap",
        "duration": "6–12 months",
        "steps": [
            "Networking fundamentals (TCP/IP, DNS, HTTP, firewalls)",
            "Linux command line and scripting (Bash/Python)",
            "Get hands-on with security tools (Wireshark, Nmap, Metasploit)",
            "Complete TryHackMe/HTB beginner paths",
            "Learn vulnerability assessment and penetration testing methodology",
            "Study compliance standards (ISO 27001, NIST, GDPR)",
            "Get entry-level cert (CompTIA Security+, CEH practical)",
            "Participate in CTF competitions and bug bounty programs"
        ],
        "resources": [
            {"name": "TryHackMe Learning Paths", "url": "https://tryhackme.com/paths", "type": "Hands-on"},
            {"name": "IBM Cybersecurity Analyst Certificate (Coursera)", "url": "https://www.coursera.org/professional-certificates/ibm-cybersecurity-analyst", "type": "Course"},
            {"name": "The Cyber Mentor - Ethical Hacking", "url": "https://academy.tcm-sec.com/p/practical-ethical-hacking-the-complete-course", "type": "Course"},
            {"name": "OWASP Web Security Testing Guide", "url": "https://owasp.org/www-project-web-security-testing-guide/", "type": "Reference"},
            {"name": "Hack The Box", "url": "https://www.hackthebox.com/", "type": "Practice"}
        ]
    },
    "general": {
        "title": "Software Engineering Fundamentals",
        "duration": "Ongoing",
        "steps": [
            "Master at least one programming language deeply",
            "Learn data structures and algorithms (LeetCode/HackerRank)",
            "Practice version control (Git/GitHub) and collaboration workflows",
            "Understand software development lifecycle (Agile/Scrum)",
            "Learn debugging, testing, and clean code principles",
            "Study system design basics (scalability, databases, APIs)",
            "Build communication and documentation skills",
            "Create a strong LinkedIn/GitHub profile"
        ],
        "resources": [
            {"name": "LeetCode 75 Study Plan", "url": "https://leetcode.com/studyplan/leetcode-75/", "type": "Practice"},
            {"name": "GitHub Student Developer Pack", "url": "https://education.github.com/pack", "type": "Tools"},
            {"name": "Google Tech Dev Guide", "url": "https://techdevguide.withgoogle.com/", "type": "Guide"},
            {"name": "System Design Primer (GitHub)", "url": "https://github.com/donnemartin/system-design-primer", "type": "Reference"},
            {"name": "freeCodeCamp Interview Prep", "url": "https://www.freecodecamp.org/learn/coding-interview-prep/", "type": "Interview"}
        ]
    }
}

def get_roadmap(role: str):
    if not role:
        return []
    if role in ROADMAPS:
        return ROADMAPS[role]
    #partial match
    for key in ROADMAPS:
        if key.lower() in role.lower() or role.lower() in key.lower():
            return ROADMAPS[key]
    return []

# --- HYBRID ROADMAP GENERATOR LOGIC ---

# Lazy loading of model to avoid slow startup
_embedder = None
def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer('all-MiniLM-L6-v2')
    return _embedder

def compute_skill_gaps(user_skills, role):
    base_roadmap = get_roadmap(role)
    if not base_roadmap:
        return []
        
    # Baseline skills per role to compare against
    role_skills_map = {
        "data science": ["sql", "python", "pandas", "numpy", "matplotlib", "seaborn", "tableau", "power bi", "statistics", "machine learning"],
        "machine learning": ["python", "algorithms", "scikit-learn", "tensorflow", "pytorch", "flask", "fastapi", "mlops", "ci/cd", "deep learning"],
        "web development": ["html", "css", "javascript", "react.js", "redux", "node.js", "express", "database", "docker", "system design"],
        "cybersecurity": ["networking", "linux", "wireshark", "nmap", "metasploit", "penetration testing", "compliance", "firewalls"],
        "general": ["programming", "algorithms", "git", "github", "agile", "testing", "system design", "clean code"]
    }
    
    # find closest role key
    role_key = "general"
    for key in role_skills_map:
        if key in role.lower() or role.lower() in key:
            role_key = key
            break
            
    role_skills = role_skills_map.get(role_key, role_skills_map["general"])
    
    if not user_skills:
        return role_skills
        
    embedder = get_embedder()
    try:
        user_embeddings = embedder.encode(user_skills)
        role_embeddings = embedder.encode(role_skills)
        
        similarity = cosine_similarity(role_embeddings, user_embeddings)
        
        gaps = []
        for i, r_skill in enumerate(role_skills):
            max_sim = np.max(similarity[i]) if len(user_skills) > 0 else 0
            if max_sim < 0.5: # similarity threshold
                gaps.append(r_skill)
                
        return gaps
    except Exception as e:
        print(f"Error computing gaps: {e}")
        return role_skills
        
def generate_llm_roadmap(role, user_skills, gaps):
    # Setup connection using centralized config
    try:
        conn = mysql.connector.connect(**config.MYSQL_CONFIG)
    except Exception:
        conn = None
            
    skills_key = ",".join(sorted(list(set([s.lower() for s in user_skills if s]))))
    cache_hash = hashlib.md5(f"{role}_{skills_key}".encode()).hexdigest()
    
    if conn:
        try:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS roadmap_cache (
                    hash_key VARCHAR(64) PRIMARY KEY,
                    role VARCHAR(100),
                    roadmap_data TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()
            
            cursor.execute("SELECT roadmap_data FROM roadmap_cache WHERE hash_key = %s", (cache_hash,))
            result = cursor.fetchone()
            if result:
                cursor.close()
                conn.close()
                return json.loads(result[0])
                
            cursor.close()
        except Exception as e:
            print(f"DB Error: {e}")
            
    prompt = f"""
    You are a career advisor. Create a personalized, step-by-step roadmap for a {role} role.
    The user's current skills are: {', '.join(user_skills) if user_skills else 'None'}.
    The skill gaps identified are: {', '.join(gaps) if gaps else 'None'}.
    Provide the roadmap focusing primarily on the skill gaps and how to reach the target role. 
    Use a professional and clear tone. Format as a numbered list.
    """
    
    llm_payload = {
        "model": "llama3",
        "prompt": prompt,
        "stream": False
    }
    
    result_data = None
    
    try:
        response = requests.post("http://localhost:11434/api/generate", json=llm_payload, timeout=60)
        response.raise_for_status()
        llm_text = response.json().get("response", "Could not generate roadmap.")
        
        result_data = {
            "mode": "llm",
            "role": role,
            "roadmap": llm_text,
            "focus_areas": gaps
        }
        
        if conn:
            try:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO roadmap_cache (hash_key, role, roadmap_data)
                    VALUES (%s, %s, %s)
                    ON DUPLICATE KEY UPDATE roadmap_data=%s
                """, (cache_hash, role, json.dumps(result_data), json.dumps(result_data)))
                conn.commit()
                cursor.close()
            except Exception as e:
                print(f"DB Insert Error: {e}")
    except Exception as e:
        print(f"Ollama Error: {e}")
        # fallback to static if llm fails
        base_roadmap = get_roadmap(role)
        result_data = {
            "mode": "static",
            "role": role,
            "recommended_roadmap": base_roadmap,
            "focus_areas": gaps,
            "error": "LLM generation failed."
        }
        
    if conn:
        conn.close()
        
    return result_data

def generate_roadmap(role, user_skills=None, use_llm=False):
    if not role:
        return {"error": "Role is required"}

    base_roadmap = get_roadmap(role)

    # If no skills provided → fallback
    if not user_skills:
        return base_roadmap

    # Step 1: Compute gaps
    gaps = compute_skill_gaps(user_skills, role)

    # Step 2: Decision logic
    if not use_llm or len(gaps) < 3:
        
        return {
            "mode": "static",
            "role": role,
            "recommended_roadmap": base_roadmap,
            "focus_areas": gaps
        }

    # Step 3: LLM path (optional)
    return generate_llm_roadmap(role, user_skills, gaps)
