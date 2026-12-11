import sqlite3, json
from pathlib import Path
from datetime import datetime

DB_PATH = Path(__file__).resolve().parents[1] / "database" / "inspections.db"

def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)

def init_db():
    with connect() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS inspections (
            id TEXT PRIMARY KEY, created_at TEXT, original_path TEXT,
            annotated_path TEXT, detections_json TEXT, notes TEXT
        )""")

def save_inspection(ident, original_path, annotated_path, detections, notes):
    with connect() as con:
        con.execute("INSERT OR REPLACE INTO inspections VALUES (?, ?, ?, ?, ?, ?)",
                    (ident, datetime.now().isoformat(timespec="seconds"),
                     original_path, annotated_path, json.dumps(detections), notes))

def list_inspections():
    with connect() as con:
        rows = con.execute("SELECT id, created_at, original_path, annotated_path, detections_json, notes FROM inspections ORDER BY created_at DESC").fetchall()
    return [{"ID": r[0], "Created": r[1], "Original image": r[2],
             "Annotated image": r[3], "Detection count": len(json.loads(r[4] or "[]")),
             "Notes": r[5]} for r in rows]
