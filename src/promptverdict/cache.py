"""SQLite cache, so an interrupted run resumes instead of starting again."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from .config import ModelConfig


class Cache:
    def __init__(self, path: Path | str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, output TEXT)")

    @staticmethod
    def key(model: ModelConfig, prompt: str, user_input: str, sample: int) -> str:
        """Everything that can change the answer must be part of the key."""
        parts = [
            model.provider,
            model.name,
            model.base_url,
            model.temperature,
            model.max_tokens,
            prompt,
            user_input,
            sample,
        ]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    def get(self, key: str) -> str | None:
        row = self.db.execute("SELECT output FROM responses WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, key: str, output: str) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO responses VALUES (?, ?)", (key, output))

    def close(self) -> None:
        self.db.close()
