"""
database.py - Local SQLite Storage for WellTwin AI
Ensures 100% on-device data privacy (UN SDGs 3 & 10).
Manages tables: users, daily_metrics, resilience_logs, interventions.
Stores data in the directory set by WELLTWIN_DB_DIR (defaults to ./data next to this file).
"""

import os
import sqlite3
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any

DB_DIR = Path(os.environ.get("WELLTWIN_DB_DIR", Path(__file__).resolve().parent / "data"))
DB_PATH = DB_DIR / "welltwin.db"


def get_connection() -> sqlite3.Connection:
    """Returns a connection to the local SQLite database."""
    DB_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Creates the database and necessary tables using prepared statements if they do not exist."""
    with get_connection() as conn:
        cursor = conn.cursor()
        
        # 1. Table users
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Ensure default user exists
        cursor.execute("SELECT COUNT(*) FROM users")
        if cursor.fetchone()[0] == 0:
            cursor.execute("INSERT INTO users (id, username) VALUES (1, 'Usuario Principal')")

        # 2. Table daily_metrics
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS daily_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER DEFAULT 1,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                sleep_hours REAL,
                stress_level INTEGER,
                mood_score INTEGER,
                activity_minutes INTEGER,
                notes TEXT
            )
        """)
        cursor.execute("PRAGMA table_info(daily_metrics)")
        cols = [row[1] for row in cursor.fetchall()]
        if "user_id" not in cols:
            cursor.execute("ALTER TABLE daily_metrics ADD COLUMN user_id INTEGER DEFAULT 1")
        if "notes" not in cols:
            cursor.execute("ALTER TABLE daily_metrics ADD COLUMN notes TEXT")

        # 3. Table resilience_logs
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS resilience_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER DEFAULT 1,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                score INTEGER,
                detected_risk TEXT,
                thought_process TEXT
            )
        """)
        cursor.execute("PRAGMA table_info(resilience_logs)")
        res_cols = [row[1] for row in cursor.fetchall()]
        if "user_id" not in res_cols:
            cursor.execute("ALTER TABLE resilience_logs ADD COLUMN user_id INTEGER DEFAULT 1")
        if "diagnosis" not in res_cols:
            cursor.execute("ALTER TABLE resilience_logs ADD COLUMN diagnosis TEXT")

        # 4. Table interventions
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS interventions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER DEFAULT 1,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                title TEXT,
                category TEXT,
                completed BOOLEAN DEFAULT 0
            )
        """)
        cursor.execute("PRAGMA table_info(interventions)")
        int_cols = [row[1] for row in cursor.fetchall()]
        if "user_id" not in int_cols:
            cursor.execute("ALTER TABLE interventions ADD COLUMN user_id INTEGER DEFAULT 1")
        if "duration_minutes" not in int_cols:
            cursor.execute("ALTER TABLE interventions ADD COLUMN duration_minutes INTEGER DEFAULT 3")
        if "steps_json" not in int_cols:
            cursor.execute("ALTER TABLE interventions ADD COLUMN steps_json TEXT")
        if "explanation" not in int_cols:
            cursor.execute("ALTER TABLE interventions ADD COLUMN explanation TEXT")

        conn.commit()


def get_users() -> List[Dict[str, Any]]:
    """Returns list of registered users."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id, username, created_at FROM users ORDER BY id ASC")
        rows = cursor.fetchall()
        return [{"id": row["id"], "username": row["username"], "created_at": row["created_at"]} for row in rows]


def create_user(username: str) -> int:
    """Creates a new user and returns user_id."""
    init_db()
    username = username.strip()
    if not username:
        raise ValueError("El nombre de usuario no puede estar vacío.")
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("INSERT INTO users (username) VALUES (?)", (username,))
        conn.commit()
        return cursor.lastrowid


def save_daily_metric(sleep_hours: float, stress_level: int, mood_score: int, activity_minutes: int, notes: str = "", user_id: int = 1) -> int:
    """Inserts a new daily metric record using prepared statements."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO daily_metrics (user_id, sleep_hours, stress_level, mood_score, activity_minutes, notes)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (user_id, sleep_hours, stress_level, mood_score, activity_minutes, notes))
        conn.commit()
        return cursor.lastrowid


def save_resilience_eval(score: int, detected_risk: str, thought_process: str, diagnosis: str = "", user_id: int = 1) -> int:
    """Saves the resilience index evaluation generated by Gemma 4 using prepared statements."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO resilience_logs (user_id, score, detected_risk, thought_process, diagnosis)
            VALUES (?, ?, ?, ?, ?)
        """, (user_id, score, detected_risk, thought_process, diagnosis))
        conn.commit()
        return cursor.lastrowid


def save_intervention(title: str, category: str, completed: bool = False, user_id: int = 1,
                       duration_minutes: int = 3, steps: Optional[List[str]] = None, explanation: str = "") -> int:
    """Saves a micro-intervention triggered by Gemma 4 using prepared statements."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO interventions (user_id, title, category, completed, duration_minutes, steps_json, explanation)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (user_id, title, category, 1 if completed else 0, duration_minutes, json.dumps(steps or []), explanation))
        conn.commit()
        return cursor.lastrowid


def get_recent_history(days: int = 7, user_id: int = 1) -> List[Dict[str, Any]]:
    """Returns a formatted summary of daily metrics and resilience evaluations from the last N days for a specific user."""
    init_db()
    cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT 
                dm.id,
                dm.timestamp,
                dm.sleep_hours,
                dm.stress_level,
                dm.mood_score,
                dm.activity_minutes,
                dm.notes,
                (SELECT score FROM resilience_logs rl WHERE rl.user_id = dm.user_id AND date(rl.timestamp) = date(dm.timestamp) ORDER BY rl.id DESC LIMIT 1) AS resilience_score,
                (SELECT detected_risk FROM resilience_logs rl WHERE rl.user_id = dm.user_id AND date(rl.timestamp) = date(dm.timestamp) ORDER BY rl.id DESC LIMIT 1) AS detected_risk
            FROM daily_metrics dm
            WHERE dm.user_id = ? AND dm.timestamp >= ?
            ORDER BY dm.id DESC
            LIMIT 14
        """, (user_id, cutoff))
        rows = cursor.fetchall()
        
        history = []
        for row in reversed(rows):
            history.append({
                "timestamp": row["timestamp"],
                "sleep_hours": row["sleep_hours"],
                "stress_level": row["stress_level"],
                "mood_score": row["mood_score"],
                "activity_minutes": row["activity_minutes"],
                "notes": row["notes"] if row["notes"] is not None else "",
                "resilience_score": row["resilience_score"] if row["resilience_score"] is not None else 85,
                "detected_risk": row["detected_risk"] if row["detected_risk"] is not None else "None"
            })
        return history


def get_latest_resilience_score(user_id: int = 1) -> int:
    """Returns the most recent resilience score or default baseline 85."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT score FROM resilience_logs WHERE user_id = ? ORDER BY id DESC LIMIT 1", (user_id,))
        row = cursor.fetchone()
        return row["score"] if row else 85


def get_latest_resilience_eval(user_id: int = 1) -> Dict[str, Any]:
    """Returns the most recent resilience evaluation dict for a user."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM resilience_logs WHERE user_id = ? ORDER BY id DESC LIMIT 1", (user_id,))
        row = cursor.fetchone()
        if row:
            return {
                "id": row["id"],
                "timestamp": row["timestamp"],
                "score": row["score"],
                "detected_risk": row["detected_risk"],
                "thought_process": row["thought_process"],
                "diagnosis": row["diagnosis"] if "diagnosis" in row.keys() and row["diagnosis"] else ""
            }
        return {
            "score": 85,
            "detected_risk": "None",
            "thought_process": "Gemelo Digital inicializado. Esperando primer reporte diario.",
            "diagnosis": ""
        }


def get_latest_intervention(user_id: int = 1) -> Optional[Dict[str, Any]]:
    """Returns the most recent intervention from SQLite for a user."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM interventions WHERE user_id = ? ORDER BY id DESC LIMIT 1", (user_id,))
        row = cursor.fetchone()
        if row:
            row_keys = row.keys()
            steps_raw = row["steps_json"] if "steps_json" in row_keys and row["steps_json"] else "[]"
            try:
                steps = json.loads(steps_raw)
            except (json.JSONDecodeError, TypeError):
                steps = []
            return {
                "id": row["id"],
                "timestamp": row["timestamp"],
                "title": row["title"],
                "category": row["category"],
                "completed": bool(row["completed"]),
                "duration_minutes": row["duration_minutes"] if "duration_minutes" in row_keys and row["duration_minutes"] else 3,
                "steps": steps,
                "explanation": row["explanation"] if "explanation" in row_keys and row["explanation"] else ""
            }
        return None


def mark_intervention_completed(intervention_id: int, completed: bool = True) -> None:
    """Updates the completed status of an intervention in SQLite."""
    init_db()
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            UPDATE interventions
            SET completed = ?
            WHERE id = ?
        """, (1 if completed else 0, intervention_id))
        conn.commit()


