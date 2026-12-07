"""SQLite 저장소 (서버가 재시작되어도 댓글·설정 이력이 유지된다)"""
import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from .schemas import SettingsModel

KST = timezone(timedelta(hours=9))
_lock = threading.RLock()


def db_path() -> str:
    return os.getenv("DB_PATH", str(Path(__file__).resolve().parent.parent / "data" / "app.db"))


def now_iso() -> str:
    return datetime.now(KST).isoformat()


@contextmanager
def _conn():
    with _lock:
        con = sqlite3.connect(db_path(), timeout=10)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        finally:
            con.close()


def init_db() -> None:
    Path(db_path()).parent.mkdir(parents=True, exist_ok=True)
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS comments (
            comment_id TEXT PRIMARY KEY, post_id TEXT NOT NULL, author TEXT NOT NULL, content TEXT NOT NULL,
            platform TEXT, created_at TEXT, received_at TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
            ai_reply TEXT, tools_used TEXT DEFAULT '[]', error_type TEXT, error_message TEXT, note TEXT,
            attempts INTEGER NOT NULL DEFAULT 0, processed_at TEXT)""")
        c.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")


def _row(r: sqlite3.Row) -> dict:
    d = dict(r)
    d["tools_used"] = json.loads(d.get("tools_used") or "[]")
    return d


def insert_comment(c: dict) -> bool:
    """신규면 True, 동일 comment_id 가 이미 있으면 False (중복 이벤트 -> 재처리하지 않음)"""
    with _conn() as con:
        cur = con.execute(
            "INSERT OR IGNORE INTO comments (comment_id, post_id, author, content, platform, created_at, received_at, status)"
            " VALUES (?,?,?,?,?,?,?, 'pending')",
            (c["comment_id"], c["post_id"], c["author"], c["content"], c.get("platform"),
             c["created_at"].isoformat() if c.get("created_at") else None, now_iso()))
        return cur.rowcount == 1


def get_comment(comment_id: str) -> Optional[dict]:
    with _conn() as con:
        r = con.execute("SELECT * FROM comments WHERE comment_id=?", (comment_id,)).fetchone()
        return _row(r) if r else None


def list_comments(limit: int = 100, status: Optional[str] = None) -> list:
    q, args = "SELECT * FROM comments", []
    if status:
        q += " WHERE status=?"; args.append(status)
    q += " ORDER BY received_at DESC LIMIT ?"; args.append(limit)
    with _conn() as con:
        return [_row(r) for r in con.execute(q, args).fetchall()]


def counts() -> dict:
    with _conn() as con:
        rows = con.execute("SELECT status, COUNT(*) n FROM comments GROUP BY status").fetchall()
    out = {"total": 0, "pending": 0, "processing": 0, "completed": 0, "failed": 0}
    for r in rows:
        out[r["status"]] = r["n"]; out["total"] += r["n"]
    return out


def claim_for_processing(comment_id: str) -> bool:
    """pending/failed -> processing 을 원자적으로 전환. 이미 다른 작업이 잡았으면 False (중복 답장 방지)"""
    with _conn() as con:
        cur = con.execute(
            "UPDATE comments SET status='processing', attempts=attempts+1, error_type=NULL, error_message=NULL, note=NULL"
            " WHERE comment_id=? AND status IN ('pending','failed')", (comment_id,))
        return cur.rowcount == 1


def mark_completed(comment_id: str, reply: str, tools_used: list) -> None:
    with _conn() as con:
        con.execute("UPDATE comments SET status='completed', ai_reply=?, tools_used=?, processed_at=?,"
                    " error_type=NULL, error_message=NULL WHERE comment_id=?",
                    (reply, json.dumps(tools_used, ensure_ascii=False), now_iso(), comment_id))


def mark_failed(comment_id: str, error_type: str, message: str) -> None:
    with _conn() as con:
        con.execute("UPDATE comments SET status='failed', error_type=?, error_message=?, processed_at=? WHERE comment_id=?",
                    (error_type, message[:500], now_iso(), comment_id))


def mark_skipped(comment_id: str, note: str) -> None:
    """자동 답장 OFF 정책: 댓글은 저장, 답변은 생성하지 않고 pending 으로 되돌린다."""
    with _conn() as con:
        con.execute("UPDATE comments SET status='pending', note=?, attempts=MAX(attempts-1,0) WHERE comment_id=?",
                    (note, comment_id))


def get_settings() -> SettingsModel:
    with _conn() as con:
        rows = {r["key"]: json.loads(r["value"]) for r in con.execute("SELECT * FROM settings").fetchall()}
    return SettingsModel(**rows)


def save_settings(values: dict) -> SettingsModel:
    with _conn() as con:
        for k, v in values.items():
            con.execute("INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (k, json.dumps(v, ensure_ascii=False)))
    return get_settings()
