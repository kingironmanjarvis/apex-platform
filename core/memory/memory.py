"""
APEX Memory System — 4-tier persistent memory
STM (dict) → LTM (JSON file) → Episodic (sessions) → Procedural (patterns)
"""
import os, json, time, hashlib
from typing import Any, Dict, List, Optional
from pathlib import Path
from datetime import datetime

MEMORY_DIR = Path(__file__).parent / "store"
MEMORY_DIR.mkdir(exist_ok=True)

LTM_FILE       = MEMORY_DIR / "ltm.json"
EPISODIC_FILE  = MEMORY_DIR / "episodic.json"
PROCEDURAL_FILE= MEMORY_DIR / "procedural.json"


def _load(path: Path) -> Dict:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return {}
    return {}


def _save(path: Path, data: Dict):
    path.write_text(json.dumps(data, indent=2, default=str))


class MemorySystem:
    """
    Tier 1 — STM: in-process dict, session-scoped
    Tier 2 — LTM: persistent JSON, fact store
    Tier 3 — Episodic: session narratives with context
    Tier 4 — Procedural: learned patterns and workflows
    """

    def __init__(self):
        self.stm: Dict[str, Any]     = {}       # Tier 1: fast, ephemeral
        self.ltm: Dict[str, Any]     = _load(LTM_FILE)       # Tier 2
        self.episodic: List[Dict]    = _load(EPISODIC_FILE).get("sessions", [])  # Tier 3
        self.procedural: Dict        = _load(PROCEDURAL_FILE) # Tier 4
        self.session_id = hashlib.md5(str(time.time()).encode()).hexdigest()[:8]
        self._current_session: List[Dict] = []

    # ── TIER 1: STM ──
    def stm_set(self, key: str, value: Any):
        self.stm[key] = {"value": value, "ts": time.time()}

    def stm_get(self, key: str, default=None) -> Any:
        entry = self.stm.get(key)
        return entry["value"] if entry else default

    def stm_all(self) -> Dict:
        return {k: v["value"] for k, v in self.stm.items()}

    # ── TIER 2: LTM ──
    def ltm_set(self, key: str, value: Any, tags: List[str] = None):
        self.ltm[key] = {
            "value": value, "tags": tags or [],
            "ts": time.time(), "updated": datetime.now().isoformat()
        }
        _save(LTM_FILE, self.ltm)

    def ltm_get(self, key: str, default=None) -> Any:
        entry = self.ltm.get(key)
        return entry["value"] if entry else default

    def ltm_search(self, query: str, limit: int = 5) -> List[Dict]:
        """Simple keyword search over LTM keys and string values."""
        q = query.lower()
        results = []
        for key, entry in self.ltm.items():
            val_str = str(entry.get("value", "")).lower()
            if q in key.lower() or q in val_str:
                results.append({"key": key, **entry})
            if len(results) >= limit:
                break
        return results

    def ltm_all(self) -> Dict:
        return {k: v["value"] for k, v in self.ltm.items()}

    # ── TIER 3: EPISODIC ──
    def episode_add(self, role: str, content: str, metadata: Dict = None):
        entry = {
            "session_id": self.session_id,
            "role": role,
            "content": content,
            "ts": time.time(),
            "metadata": metadata or {}
        }
        self._current_session.append(entry)

    def episode_commit(self, summary: str = ""):
        """Save current session to episodic store."""
        if not self._current_session:
            return
        session = {
            "session_id": self.session_id,
            "summary": summary,
            "ts_start": self._current_session[0]["ts"],
            "ts_end": time.time(),
            "turns": len(self._current_session),
            "events": self._current_session[-10:],  # last 10 for storage
        }
        self.episodic.append(session)
        _save(EPISODIC_FILE, {"sessions": self.episodic[-100:]})  # keep last 100
        self._current_session = []

    def episode_recent(self, n: int = 5) -> List[Dict]:
        return self.episodic[-n:]

    # ── TIER 4: PROCEDURAL ──
    def procedure_learn(self, pattern: str, solution: str, success_rate: float = 1.0):
        key = hashlib.md5(pattern.encode()).hexdigest()[:12]
        if key in self.procedural:
            # Update existing — running average
            existing = self.procedural[key]
            runs = existing.get("runs", 1)
            existing["success_rate"] = (existing["success_rate"] * runs + success_rate) / (runs + 1)
            existing["runs"] = runs + 1
            existing["solution"] = solution  # update to latest
        else:
            self.procedural[key] = {
                "pattern": pattern, "solution": solution,
                "success_rate": success_rate, "runs": 1,
                "ts": time.time()
            }
        _save(PROCEDURAL_FILE, self.procedural)

    def procedure_lookup(self, pattern: str, threshold: float = 0.6) -> Optional[str]:
        p = pattern.lower()
        best = None
        best_score = 0.0
        for entry in self.procedural.values():
            ep = entry["pattern"].lower()
            # simple overlap score
            words_p = set(p.split())
            words_e = set(ep.split())
            if not words_p:
                continue
            overlap = len(words_p & words_e) / len(words_p)
            if overlap > best_score and overlap >= threshold and entry["success_rate"] > 0.5:
                best_score = overlap
                best = entry["solution"]
        return best

    # ── CONSOLIDATION ──
    def consolidate(self):
        """Promote important STM items to LTM. Call at session end."""
        promoted = 0
        for key, entry in self.stm.items():
            val = entry["value"]
            # Promote if it looks like structured knowledge
            if isinstance(val, (dict, list)) or (isinstance(val, str) and len(val) > 50):
                self.ltm_set(f"stm_promoted_{key}", val, tags=["auto-promoted"])
                promoted += 1
        return promoted

    def stats(self) -> Dict:
        return {
            "stm_items":        len(self.stm),
            "ltm_items":        len(self.ltm),
            "episodic_sessions":len(self.episodic),
            "procedures":       len(self.procedural),
            "session_id":       self.session_id,
        }


# Singleton
memory = MemorySystem()
