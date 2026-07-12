"""
Centralized configuration for the Internship Recommendation System.
All settings are loaded from environment variables (via .env file).
See .env.example for the full list of configurable values.
"""

import os
from dotenv import load_dotenv

# Load .env file from the project root (same directory as this file)
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(_BASE_DIR, ".env"))

# ── Database ────────────────────────────────────────────────────────
MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "internship_db")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))

MYSQL_CONFIG = {
    "host": MYSQL_HOST,
    "user": MYSQL_USER,
    "password": MYSQL_PASSWORD,
    "database": MYSQL_DATABASE,
    "port": MYSQL_PORT,
}

# ── File Paths ──────────────────────────────────────────────────────
# Defaults assume the dataset_collection folder is one level up from
# the project directory.  Override in .env for other layouts.
INTERNSHIPS_CSV_PATH = os.getenv(
    "INTERNSHIPS_CSV_PATH",
    os.path.join(_BASE_DIR, "..", "dataset_collection", "scraped_internship.csv"),
)

INTENT_DATASET_PATH = os.getenv(
    "INTENT_DATASET_PATH",
    os.path.join(_BASE_DIR, "..", "dataset_collection", "new_intent_dataset.csv"),
)

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    os.path.join(_BASE_DIR, "models", "intent_classifier_V1.pkl"),
)

# ── Flask ───────────────────────────────────────────────────────────
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "False").lower() in ("true", "1", "yes")
FLASK_SECRET_KEY = os.getenv("FLASK_SECRET_KEY", "")
