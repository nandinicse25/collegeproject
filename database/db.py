"""
Verinews-X: SQLite Database Module (database/db.py)

Manages local SQLite database operations:
- Stores verification history (text, prediction, confidence, trust scores, timestamps)
- Retrieves recent analyses for the audit table
- Clears history on demand
"""

import os
import sqlite3
import datetime
import logging

logger = logging.getLogger('verinews.db')

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATABASE_DIR = os.path.join(BASE_DIR, 'database')
DB_PATH = os.path.join(DATABASE_DIR, 'verinews.db')


def get_connection():
    """Returns a SQLite connection with row factory configured."""
    os.makedirs(DATABASE_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initializes the database schema if it doesn't already exist."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT,
                text TEXT NOT NULL,
                snippet TEXT,
                prediction TEXT NOT NULL,
                trust_score REAL,
                prob_real REAL,
                prob_fake REAL,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()
    logger.info(f"Database schema initialized at {DB_PATH}")


def save_analysis(title: str, text: str, prediction: str, trust_score: float, prob_real: float, prob_fake: float):
    """Saves a verification query record into the analyses table."""
    init_db()
    
    # Create a concise snippet for display
    clean_snippet = text.strip()
    if len(clean_snippet) > 90:
        snippet = clean_snippet[:87] + "..."
    else:
        snippet = clean_snippet

    created_at = datetime.datetime.now().strftime("%b %d, %Y - %I:%M %p")

    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO analyses (title, text, snippet, prediction, trust_score, prob_real, prob_fake, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (title or '', text, snippet, prediction, trust_score, prob_real, prob_fake, created_at))
        conn.commit()


def get_recent_analyses(limit: int = 15) -> list:
    """Retrieves the most recent verification records."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, title, text, snippet, prediction, trust_score, prob_real, prob_fake, created_at
            FROM analyses
            ORDER BY id DESC
            LIMIT ?
        """, (limit,))
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def clear_all_history():
    """Deletes all verification history records from SQLite."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM analyses")
        conn.commit()
    logger.info("All verification history cleared.")

