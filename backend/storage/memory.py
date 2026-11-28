"""Long-term memory: short facts about the user, kept in a local JSON file."""
from __future__ import annotations

import json
import os
import threading
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

from config.settings import settings

MAX_FACTS = 50
MAX_FACT_CHARS = 200


class MemoryStore:
    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or settings.data_dir / "memory.json"
        self._lock = threading.Lock()

    def all(self) -> List[Dict[str, str]]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, ValueError):
            # Keep the unreadable file for the user instead of overwriting it later.
            if self.path.is_file():
                os.replace(self.path, self.path.with_suffix(".corrupt.json"))
            return []
        return [f for f in data if isinstance(f, dict) and f.get("fact")]

    def _save(self, facts: List[Dict[str, str]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(facts, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    def add(self, fact: str) -> bool:
        """Store a fact. Returns False if it was already remembered."""
        clean = " ".join(fact.split())[:MAX_FACT_CHARS]
        if not clean:
            raise ValueError("There is nothing to remember.")
        with self._lock:
            facts = self.all()
            if any(f["fact"].lower() == clean.lower() for f in facts):
                return False
            facts.append({"fact": clean, "saved": date.today().isoformat()})
            self._save(facts[-MAX_FACTS:])
        return True

    def forget(self, keyword: str) -> List[str]:
        """Delete every fact containing the keyword and return what was removed."""
        needle = keyword.strip().lower()
        if len(needle) < 3:
            raise ValueError("Give at least three characters to identify what to forget.")
        with self._lock:
            facts = self.all()
            removed = [f["fact"] for f in facts if needle in f["fact"].lower()]
            if removed:
                self._save([f for f in facts if needle not in f["fact"].lower()])
        return removed


default_memory_store = MemoryStore()
