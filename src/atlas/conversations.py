import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any, Literal

NEW_CHAT_TITLE = "New chat"

SCHEMA = """
CREATE TABLE IF NOT EXISTS threads (
    thread_id  TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS transcript (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id  TEXT NOT NULL REFERENCES threads (thread_id),
    role       TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content    TEXT NOT NULL,
    tools      TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS transcript_by_thread ON transcript (thread_id, id);
"""

type Role = Literal["user", "assistant"]


@dataclass(frozen=True)
class ToolUse:
    """One tool call shown in the UI: what was asked and what came back."""

    name: str
    args: dict[str, Any]
    result: str


@dataclass(frozen=True)
class ChatMessage:
    """One chat bubble as the user saw it."""

    role: Role
    content: str
    tools: list[ToolUse] = field(default_factory=list)


@dataclass(frozen=True)
class Thread:
    """One conversation in the sidebar."""

    thread_id: str
    title: str


class ConversationStore:
    """The full, never-summarised record of every conversation, for the UI to show.

    LangGraph's checkpointer is the model's working memory (trimmed and summarised).
    This store is what the user saw. Both are keyed by the same thread_id.
    """

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._lock = Lock()
        with self._lock, self._conn:
            self._conn.executescript(SCHEMA)

    def add_message(self, thread_id: str, message: ChatMessage) -> None:
        """Append one bubble to a thread, creating the thread on its first message."""
        now = datetime.now(UTC).isoformat()
        tools = json.dumps([asdict(tool) for tool in message.tools])
        with self._lock, self._conn:  # one transaction: both inserts happen, or neither
            self._conn.execute(
                "INSERT OR IGNORE INTO threads (thread_id, title, created_at) VALUES (?, ?, ?)",
                (thread_id, NEW_CHAT_TITLE, now),
            )
            self._conn.execute(
                "INSERT INTO transcript (thread_id, role, content, tools, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (thread_id, message.role, message.content, tools, now),
            )

    def messages(self, thread_id: str) -> list[ChatMessage]:
        """Every bubble of a thread, oldest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, content, tools FROM transcript WHERE thread_id = ? ORDER BY id",
                (thread_id,),
            ).fetchall()
        return [
            ChatMessage(role, content, [ToolUse(**tool) for tool in json.loads(tools)])
            for role, content, tools in rows
        ]

    def list_threads(self, limit: int = 20) -> list[Thread]:
        """Conversations with at least one message, most recently active first."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT threads.thread_id, threads.title
                FROM threads JOIN transcript ON transcript.thread_id = threads.thread_id
                GROUP BY threads.thread_id
                ORDER BY MAX(transcript.id) DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [Thread(thread_id, title) for thread_id, title in rows]

    def title(self, thread_id: str) -> str | None:
        """The thread's title, or None if the thread doesn't exist yet."""
        with self._lock:
            row = self._conn.execute(
                "SELECT title FROM threads WHERE thread_id = ?", (thread_id,)
            ).fetchone()
        return str(row[0]) if row else None

    def set_title(self, thread_id: str, title: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE threads SET title = ? WHERE thread_id = ?", (title, thread_id)
            )

    def close(self) -> None:
        self._conn.close()
