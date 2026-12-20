import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver


def get_checkpointer(db_path: Path) -> SqliteSaver:
    """Open (or create) the SQLite file that stores every conversation's checkpoints."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path, check_same_thread=False)
    return SqliteSaver(connection)
