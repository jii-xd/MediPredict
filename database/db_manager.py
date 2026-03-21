import os
import sqlite3
import json
from datetime import datetime

class HealthcareDBManager:
    def __init__(self, db_path: str = "database/healthcare.db", schema_path: str = "database/schema.sql"):
        self.db_path = db_path
        self.schema_path = schema_path
        self._initialize_db()
        
    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize_db(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = self._get_connection()
        try:
            if os.path.exists(self.schema_path):
                with open(self.schema_path, 'r') as f:
                    schema_script = f.read()
                conn.executescript(schema_script)
                conn.commit()
                print("Database initialized successfully.")
            else:
                print(f"Warning: Schema file not found at {self.schema_path}. Database tables might not be set up.")
        except Exception as e:
            print(f"Error initializing database: {e}")
        finally:
            conn.close()

    # User operations
    def create_user(self, username: str, password_hash: str) -> bool:
        conn = self._get_connection()
        try:
            conn.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                (username, password_hash)
            )
            conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False  # Username exists
        finally:
            conn.close()

    def get_user(self, username: str):
        conn = self._get_connection()
        try:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    # Prediction Logging
    def log_prediction(self, user_id: int, symptoms: str, predicted_disease: str, confidence_score: float, contributions: dict):
        conn = self._get_connection()
        try:
            conn.execute(
                """
                INSERT INTO predictions (user_id, symptoms, predicted_disease, confidence_score, contributions_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, symptoms, predicted_disease, confidence_score, json.dumps(contributions))
            )
            conn.commit()
        except Exception as e:
            print(f"Error logging prediction: {e}")
        finally:
            conn.close()

    def get_prediction_history(self, limit: int = 50):
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                """
                SELECT p.*, u.username FROM predictions p
                LEFT JOIN users u ON p.user_id = u.id
                ORDER BY p.created_at DESC LIMIT ?
                """,
                (limit,)
            )
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    # Chat / Query logs
    def log_query(self, user_id: int, query_text: str, response_text: str):
        conn = self._get_connection()
        try:
            conn.execute(
                "INSERT INTO queries (user_id, query_text, response_text) VALUES (?, ?, ?)",
                (user_id, query_text, response_text)
            )
            conn.commit()
        except Exception as e:
            print(f"Error logging query: {e}")
        finally:
            conn.close()

    def get_query_logs(self, limit: int = 50):
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                """
                SELECT q.*, u.username FROM queries q
                LEFT JOIN users u ON q.user_id = u.id
                ORDER BY q.created_at DESC LIMIT ?
                """,
                (limit,)
            )
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    # Conversational Chat History
    def add_chat_message(self, session_id: str, role: str, message: str):
        conn = self._get_connection()
        try:
            conn.execute(
                "INSERT INTO chat_history (session_id, role, message) VALUES (?, ?, ?)",
                (session_id, role, message)
            )
            conn.commit()
        except Exception as e:
            print(f"Error saving chat message: {e}")
        finally:
            conn.close()

    def get_chat_history(self, session_id: str, limit: int = 20):
        conn = self._get_connection()
        try:
            cursor = conn.execute(
                "SELECT role, message FROM chat_history WHERE session_id = ? ORDER BY created_at ASC LIMIT ?",
                (session_id, limit)
            )
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()
            
    def clear_chat_history(self, session_id: str):
        conn = self._get_connection()
        try:
            conn.execute("DELETE FROM chat_history WHERE session_id = ?", (session_id,))
            conn.commit()
        finally:
            conn.close()
