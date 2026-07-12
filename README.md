# 🎓 Internship Recommendation System

An AI-powered internship recommendation platform that combines **NLP**, **ML-based intent classification**, **semantic search**, and **resume analysis** to match students with relevant internship opportunities.

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Chatbot** | NLP-powered chatbot that understands internship queries and recommends roles |
| **Intent Classification** | MLP classifier (sentence-transformers + scikit-learn) that detects domains: data science, ML, web dev, cybersecurity |
| **Resume Parser** | Extracts skills, education, experience, and projects from uploaded PDF/TXT resumes |
| **ATS Scorer** | Scores resumes against ATS best practices (action verbs, quantifiable achievements, section completeness) |
| **Skill Gap Analysis** | Identifies missing critical skills and suggests improvements |
| **Internship DB** | MySQL-backed database of scraped internships with search, filter, and recommendation endpoints |
| **Career Roadmaps** | Curated step-by-step roadmaps for data science, ML, web dev, and cybersecurity tracks |
| **Cover Letter Generator** | Auto-generates a cover letter template based on resume + internship match |

## 🏗️ Architecture

```
User Query / Resume Upload
        │
        ▼
┌─────────────────────────────────────────────┐
│              Flask Web Server (app.py)       │
├──────────┬──────────┬───────────┬────────────┤
│ Chatbot  │ Resume   │ Database  │  Roadmap   │
│ Routes   │ Routes   │ Routes    │  Routes    │
└────┬─────┴────┬─────┴─────┬─────┴─────┬──────┘
     │          │           │           │
     ▼          ▼           ▼           ▼
  model.py  resume_parser  MySQL DB  roadmap.py
     │        .py           (db.py)
     │          │
     ▼          ▼
  Intent     Skill         base.py
  Classifier  Extraction   (TF-IDF +
  + Semantic  + ATS Score   Embeddings)
  Recommender
```

## 📋 Prerequisites

- **Python** 3.9+
- **MySQL** 5.7+ (or MariaDB)
- **NLTK data** (downloaded automatically on first run)

## 🚀 Setup & Installation

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd test_web_ext
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

```bash
copy .env.example .env       # Windows
# cp .env.example .env       # macOS/Linux
```

Edit `.env` and fill in your MySQL credentials:

```env
MYSQL_PASSWORD=your_actual_password
```

### 5. Set Up the Database

Create the MySQL database and table:

```sql
CREATE DATABASE IF NOT EXISTS internship_db;
USE internship_db;

CREATE TABLE IF NOT EXISTS internships (
    id INT AUTO_INCREMENT PRIMARY KEY,
    title VARCHAR(255),
    company VARCHAR(255),
    skills TEXT,
    location VARCHAR(255),
    mode VARCHAR(50),
    source VARCHAR(255),
    popularity INT DEFAULT 0,
    rating DECIMAL(3,1) DEFAULT 0.0,
    company_prestige VARCHAR(50)
);
```

Seed it with data:

```bash
python creating_dummy_db.py
```

### 6. Train or Place the Intent Classifier

If you have a pre-trained model, place it at `models/intent_classifier_V1.pkl`.

To retrain from scratch:

```python
from model import trainIntentClassifier
trainIntentClassifier()
```

### 7. Run the Application

```bash
python app.py
```

Visit **http://localhost:5000** in your browser.

## 📁 Project Structure

```
test_web_ext/
├── app.py                  # Flask application — all routes
├── config.py               # Centralized configuration (env vars)
├── db.py                   # Database connection utility
├── model.py                # Intent classifier, skill extractor, recommender pipeline
├── base.py                 # Hybrid TF-IDF + embedding recommendation engine
├── resume_parser.py        # Resume parsing, ATS scoring, skill extraction
├── roadmap.py              # Career roadmaps + optional LLM generation
├── creating_dummy_db.py    # Database seed script
├── test_parser.py          # Basic integration test
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── .gitignore              # Git ignore rules
├── models/
│   └── intent_classifier_V1.pkl  # Trained intent classifier
├── static/
│   ├── chat.js             # Chat interface logic
│   ├── upload.js           # Resume upload logic
│   ├── style.css           # Stylesheet
│   ├── toggle_chat.js      # Chat toggle
│   ├── roadmap.js          # Roadmap display
│   └── tailwind_config.js  # Tailwind configuration
└── templates/
    └── index.html          # Main HTML template
```

## 🔌 API Endpoints

### Chatbot
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Serve the web interface |
| POST | `/api/chat` | Send a query to the chatbot |

### Resume
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/resume/upload` | Upload and parse a resume (PDF/TXT) |
| POST | `/api/resume/analyze` | Full resume analysis with recommendations |
| POST | `/api/resume/recommend` | Get personalized internship recommendations |
| POST | `/api/resume/recommend-db` | Recommendations from MySQL only |
| POST | `/api/resume/suggestions` | Get resume improvement suggestions |
| POST | `/api/resume/cover-letter` | Generate a cover letter template |

### Database
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Health check with DB status |
| GET | `/api/db/internships` | List internships |
| GET | `/api/db/internships/<id>` | Get internship by ID |
| GET | `/api/db/internships/search?q=` | Search internships |
| GET | `/api/db/internships/recommend?skills=` | Skill-based recommendations |

### Roadmap
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/roadmap` | Get a career roadmap for a track |

## 🧪 Testing

Run the basic integration test:

```bash
python test_parser.py
```

## 📄 License

This project was developed as part of an academic internship program.
