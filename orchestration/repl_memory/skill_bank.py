"""
SkillBank: Structured knowledge abstraction layer for orchestration memory.

Sits above the EpisodicStore as a derived, compressed knowledge layer.
Raw trajectories remain in episodic.db for replay evaluation; skills are
a materialized view optimized for inference-time prompt injection.

Based on: SkillRL (Xia et al., arXiv:2602.08234, Feb 2026)
Enhanced with: provenance tracking, effectiveness scoring, lineage (parent_id),
               multi-teacher distillation, recursive evolution.

See also: ALMA (Xiong et al., 2026) — meta-learned memory designs
          (implemented in replay evaluation harness)
"""

from __future__ import annotations

from src.embedding_dims import resolve_store_embedding_dim
import json
import logging
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence
import math

import numpy as np

from src.features import features

from .swm_lite import rerank_candidates_jepa_swm

_REPO_ROOT = Path(__file__).resolve().parents[2]

logger = logging.getLogger(__name__)

# Storage paths (RAID array per CLAUDE.md)
DEFAULT_SKILLBANK_PATH = _REPO_ROOT / "orchestration/repl_memory/sessions"

def skill_embedding_text(
    title: str,
    when_to_apply: str | None,
    task_types: "str | list | None",
) -> str:
    """THE canonical skill embedding text. Place the skill in TASK space,
    because a task embedding is what it is matched against at retrieval
    (SkillRetriever.retrieve_for_task passes the task's vector as the query).

    Single definition on purpose: the 2026-07-05 episodic incident began with
    four write-site conventions coexisting, so the vector encoded its writer.
    The distillation pipeline previously embedded ``f"{title}: {principle}"`` —
    a different text space from what the backfill wrote and retrieval queried.
    Every skill writer must import this function; do not inline a variant.
    """
    parts = [f"skill:{(title or '').strip()}"]
    if when_to_apply:
        parts.append(f"when:{when_to_apply.strip()}")
    if task_types:
        types = task_types
        if isinstance(types, str):
            try:
                types = json.loads(types)
            except Exception:
                parts.append(f"task_types:{types}")
                types = None
        if isinstance(types, list) and types:
            parts.append(f"task_types:{','.join(str(t) for t in types)}")
    return " | ".join(parts)


SKILL_TYPES = ("general", "routing", "escalation", "failure_lesson", "tool_use", "decomposition")
# SWM-lite: "executable" is accepted only when ORCHESTRATOR_SWM_LITE_EXECUTABLE_SKILLS=1.
_EXECUTABLE_TYPE = "executable"


def allowed_skill_types() -> tuple:
    """SKILL_TYPES, plus 'executable' when the SWM-lite flag is on (default OFF)."""
    from .swm_lite import executable_skills_enabled

    return SKILL_TYPES + (_EXECUTABLE_TYPE,) if executable_skills_enabled() else SKILL_TYPES

# Limits
MAX_SKILLS = 500
WARN_SKILLS = 400


@dataclass
class Skill:
    """
    A structured knowledge abstraction distilled from raw trajectories.

    SkillRL uses 4 fields (id, title, principle, when_to_apply).
    We add provenance, lifecycle, and lineage for offline evaluation.

    Attributes:
        id: Unique identifier (e.g., "gen_001", "route_012", "fail_003")
        title: 3-7 word imperative title
        skill_type: One of the types in SKILL_TYPES
        principle: 1-3 sentence actionable strategy
        when_to_apply: Applicability conditions
        task_types: Applicable task types, or ["*"] for general
        source_trajectory_ids: Provenance — which raw trajectories produced this
        source_outcome: "success", "failure", or "mixed"
        confidence: 0.0-1.0, updated by recursive evolution
        retrieval_count: How often this skill has been retrieved
        effectiveness_score: Post-retrieval outcome correlation
        embedding_idx: Position in FAISS index (set on store)
        created_at: When the skill was first distilled
        updated_at: Last modification time
        revision: Incremented on evolution updates
        deprecated: Soft-delete for skills that degrade
        parent_id: Lineage — which skill this was evolved from
        teacher_model: Which teacher produced this
        distillation_run_id: Provenance — distillation run that created this skill
        batch_id: Provenance — distillation batch within the run
    """

    id: str
    title: str
    skill_type: str
    principle: str
    when_to_apply: str
    task_types: List[str] = field(default_factory=lambda: ["*"])
    source_trajectory_ids: List[str] = field(default_factory=list)
    source_outcome: str = "success"
    confidence: float = 0.5
    retrieval_count: int = 0
    effectiveness_score: float = 0.5
    embedding_idx: Optional[int] = None
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    revision: int = 1
    deprecated: bool = False
    parent_id: Optional[str] = None
    teacher_model: str = "unknown"
    distillation_run_id: Optional[str] = None
    batch_id: Optional[str] = None
    # ICSL-style counters (2612.23799): offered = surfaced as candidate,
    # picked = actually applied, reward_* = accumulated outcome reward.
    offered_count: int = 0
    picked_count: int = 0
    reward_sum: float = 0.0
    reward_count: int = 0
    # Failure-contrastive delta-skills / stale-skill decay (flag-gated consumers).
    delta_metadata: Optional[Dict[str, Any]] = None
    failure_streak: int = 0
    retrieval_weight: float = 1.0
    quarantined: bool = False

    @property
    def pick_rate(self) -> float:
        """picked_count / offered_count, or 0.0 if never offered."""
        return self.picked_count / self.offered_count if self.offered_count > 0 else 0.0

    @property
    def mean_reward(self) -> Optional[float]:
        """reward_sum / reward_count, or None if no rewards recorded."""
        return self.reward_sum / self.reward_count if self.reward_count > 0 else None

    def __post_init__(self):
        if self.skill_type not in allowed_skill_types():
            raise ValueError(
                f"Invalid skill_type '{self.skill_type}', must be one of {allowed_skill_types()}"
            )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dict (excludes embedding)."""
        return {
            "id": self.id,
            "title": self.title,
            "skill_type": self.skill_type,
            "principle": self.principle,
            "when_to_apply": self.when_to_apply,
            "task_types": self.task_types,
            "source_trajectory_ids": self.source_trajectory_ids,
            "source_outcome": self.source_outcome,
            "confidence": self.confidence,
            "retrieval_count": self.retrieval_count,
            "effectiveness_score": self.effectiveness_score,
            "embedding_idx": self.embedding_idx,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "revision": self.revision,
            "deprecated": self.deprecated,
            "parent_id": self.parent_id,
            "teacher_model": self.teacher_model,
            "distillation_run_id": self.distillation_run_id,
            "batch_id": self.batch_id,
            "offered_count": self.offered_count,
            "picked_count": self.picked_count,
            "reward_sum": self.reward_sum,
            "reward_count": self.reward_count,
            "delta_metadata": self.delta_metadata,
            "failure_streak": self.failure_streak,
            "retrieval_weight": self.retrieval_weight,
            "quarantined": self.quarantined,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Skill:
        """Deserialize from dict."""
        d = dict(data)
        for field_name in ("created_at", "updated_at"):
            if isinstance(d.get(field_name), str):
                d[field_name] = datetime.fromisoformat(d[field_name])
        if isinstance(d.get("task_types"), str):
            d["task_types"] = json.loads(d["task_types"])
        if isinstance(d.get("source_trajectory_ids"), str):
            d["source_trajectory_ids"] = json.loads(d["source_trajectory_ids"])
        if isinstance(d.get("deprecated"), int):
            d["deprecated"] = bool(d["deprecated"])
        if isinstance(d.get("delta_metadata"), str):
            d["delta_metadata"] = json.loads(d["delta_metadata"])
        if isinstance(d.get("quarantined"), int):
            d["quarantined"] = bool(d["quarantined"])
        return cls(**d)


class SkillBank:
    """
    SQLite + FAISS store for structured skills.

    Separate from episodic.db by design:
    - Different lifecycle (batch updates vs real-time writes)
    - Different FAISS index (skill embeddings vs task context embeddings)
    - Independent backup/restore (derived from episodic store)
    - Replay harness isolation (reads only episodic.db)

    Attributes:
        db_path: Path to skills.db SQLite file
        faiss_path: Directory for skill_embeddings.faiss + skill_id_map.npy
        embedding_dim: Dimensionality of skill embeddings (1024 for BGE-large)
    """

    def __init__(
        self,
        db_path: Optional[Path] = None,
        faiss_path: Optional[Path] = None,
        embedding_dim: int | None = None,
    ):
        if db_path is None:
            db_path = DEFAULT_SKILLBANK_PATH / "skills.db"
        if faiss_path is None:
            faiss_path = DEFAULT_SKILLBANK_PATH

        self.db_path = Path(db_path)
        self.faiss_path = Path(faiss_path)
        self.embedding_dim = resolve_store_embedding_dim(self.faiss_path, embedding_dim)

        # Ensure directories exist
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.faiss_path.mkdir(parents=True, exist_ok=True)

        # Initialize SQLite
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        try:
            self._conn.execute("PRAGMA busy_timeout=15000")
            if str(self.db_path) != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.Error as e:
            logger.debug("SkillBank SQLite pragma failed: %s", e)
        self._create_schema()

        # Initialize FAISS (lazy — only when first embedding is stored)
        self._embedding_store = None

    def _create_schema(self) -> None:
        """Create skills and skill_revisions tables, migrating legacy DBs in place."""
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS skills (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                skill_type TEXT NOT NULL CHECK(skill_type IN ('general', 'routing', 'escalation', 'failure_lesson', 'tool_use', 'decomposition')),
                principle TEXT NOT NULL,
                when_to_apply TEXT NOT NULL,
                task_types TEXT NOT NULL,
                source_trajectory_ids TEXT NOT NULL,
                source_outcome TEXT NOT NULL,
                confidence REAL DEFAULT 0.5,
                retrieval_count INTEGER DEFAULT 0,
                effectiveness_score REAL DEFAULT 0.5,
                embedding_idx INTEGER,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                revision INTEGER DEFAULT 1,
                deprecated INTEGER DEFAULT 0,
                parent_id TEXT,
                teacher_model TEXT NOT NULL,
                distillation_run_id TEXT,
                batch_id TEXT,
                offered_count INTEGER DEFAULT 0,
                picked_count INTEGER DEFAULT 0,
                reward_sum REAL DEFAULT 0.0,
                reward_count INTEGER DEFAULT 0,
                FOREIGN KEY (parent_id) REFERENCES skills(id)
            );

            CREATE TABLE IF NOT EXISTS skill_revisions (
                snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                skill_id TEXT NOT NULL,
                revision INTEGER NOT NULL,
                title TEXT NOT NULL,
                skill_type TEXT NOT NULL,
                principle TEXT NOT NULL,
                when_to_apply TEXT NOT NULL,
                task_types TEXT NOT NULL,
                source_trajectory_ids TEXT NOT NULL,
                source_outcome TEXT NOT NULL,
                confidence REAL NOT NULL,
                retrieval_count INTEGER NOT NULL,
                effectiveness_score REAL NOT NULL,
                embedding_idx INTEGER,
                deprecated INTEGER NOT NULL,
                parent_id TEXT,
                teacher_model TEXT NOT NULL,
                distillation_run_id TEXT,
                batch_id TEXT,
                merged_run_id TEXT,
                merged_batch_id TEXT,
                merged_trajectory_ids TEXT NOT NULL DEFAULT '[]',
                reason TEXT NOT NULL DEFAULT 'pre_merge',
                captured_at TEXT NOT NULL,
                rolled_back INTEGER DEFAULT 0,
                FOREIGN KEY (skill_id) REFERENCES skills(id)
            );

            CREATE INDEX IF NOT EXISTS idx_skill_type ON skills(skill_type);
            CREATE INDEX IF NOT EXISTS idx_confidence_desc ON skills(confidence DESC);
            CREATE INDEX IF NOT EXISTS idx_deprecated ON skills(deprecated);
            CREATE INDEX IF NOT EXISTS idx_effectiveness ON skills(effectiveness_score DESC);
            CREATE INDEX IF NOT EXISTS idx_parent_id ON skills(parent_id);
            CREATE INDEX IF NOT EXISTS idx_skill_revisions_skill_rev
                ON skill_revisions(skill_id, revision DESC, snapshot_id DESC);
            CREATE INDEX IF NOT EXISTS idx_skill_revisions_merged_run
                ON skill_revisions(merged_run_id);
        """)

        # Backward-compatible migration for existing skills.db files
        existing_cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(skills)").fetchall()
        }
        if "distillation_run_id" not in existing_cols:
            self._conn.execute("ALTER TABLE skills ADD COLUMN distillation_run_id TEXT")
        if "batch_id" not in existing_cols:
            self._conn.execute("ALTER TABLE skills ADD COLUMN batch_id TEXT")
        self._migrate_skill_types()
        cur_cols = {
            row["name"] for row in self._conn.execute("PRAGMA table_info(skills)").fetchall()
        }
        for col, ddl in (
            ("offered_count", "INTEGER DEFAULT 0"),
            ("picked_count", "INTEGER DEFAULT 0"),
            ("reward_sum", "REAL DEFAULT 0.0"),
            ("reward_count", "INTEGER DEFAULT 0"),
            ("delta_metadata", "TEXT"),
            ("failure_streak", "INTEGER DEFAULT 0"),
            ("retrieval_weight", "REAL DEFAULT 1.0"),
            ("quarantined", "INTEGER DEFAULT 0"),
        ):
            if col not in cur_cols:
                self._conn.execute(f"ALTER TABLE skills ADD COLUMN {col} {ddl}")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_distillation_run_id ON skills(distillation_run_id)"
        )

        rev_cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(skill_revisions)").fetchall()
        }
        if "rolled_back" not in rev_cols:
            self._conn.execute(
                "ALTER TABLE skill_revisions ADD COLUMN rolled_back INTEGER DEFAULT 0"
            )
        self._conn.commit()

    def _migrate_skill_types(self) -> None:
        """Expand the legacy type constraint while retaining rows and schema objects."""
        schema = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'skills'"
        ).fetchone()[0]
        pattern = r"CHECK\s*\(\s*skill_type\s+IN\s*\([^)]*\)\s*\)"
        match = re.search(pattern, schema, re.IGNORECASE)
        if not match or all(
            f"'{kind}'" in match.group() for kind in allowed_skill_types()
        ):
            return
        types = ", ".join(f"'{kind}'" for kind in allowed_skill_types())
        schema = schema[:match.start()] + f"CHECK(skill_type IN ({types}))" + schema[match.end():]
        schema = re.sub(r"^(CREATE\s+TABLE\s+)(?:IF\s+NOT\s+EXISTS\s+)?(?:\"skills\"|skills)",
                        r"\1skills_type_migration", schema, count=1, flags=re.IGNORECASE)
        objects = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE tbl_name = 'skills' "
            "AND type IN ('index', 'trigger') AND sql IS NOT NULL"
        ).fetchall()
        with self._conn:
            self._conn.execute(schema)
            self._conn.execute("INSERT INTO skills_type_migration SELECT * FROM skills")
            self._conn.execute("DROP TABLE skills")
            self._conn.execute("ALTER TABLE skills_type_migration RENAME TO skills")
            for obj in objects:
                self._conn.execute(obj[0])

    def _get_embedding_store(self):
        """Lazy-init FAISS embedding store."""
        with self._lock:
            if self._embedding_store is None:
                from .faiss_store import FAISSEmbeddingStore

                self._embedding_store = FAISSEmbeddingStore(
                    path=self.faiss_path,
                    dim=self.embedding_dim,
                    index_filename="skill_embeddings.faiss",
                    id_map_filename="skill_id_map.npy",
                )
            return self._embedding_store

    # ── CRUD ──────────────────────────────────────────────────────────────

    def store(
        self,
        skill: Skill,
        embedding: Optional[np.ndarray] = None,
    ) -> str:
        """
        Store a skill in the bank.

        Args:
            skill: Skill record to store
            embedding: Optional 1024-dim embedding for FAISS index

        Returns:
            Skill ID
        """
        # Warn on approaching limit
        with self._lock:
            current = self.count()
            if current >= MAX_SKILLS:
                logger.warning(
                    "SkillBank at capacity (%d/%d). Deprecate low-confidence skills first.",
                    current, MAX_SKILLS,
                )
            elif current >= WARN_SKILLS:
                logger.warning("SkillBank nearing capacity: %d/%d", current, MAX_SKILLS)

            # Store embedding if provided
            if embedding is not None:
                store = self._get_embedding_store()
                skill.embedding_idx = store.add(skill.id, embedding)
                store.save()

            # Upsert into SQLite
            self._conn.execute(
                """INSERT OR REPLACE INTO skills
                   (id, title, skill_type, principle, when_to_apply, task_types,
                    source_trajectory_ids, source_outcome, confidence, retrieval_count,
                    effectiveness_score, embedding_idx, created_at, updated_at,
                    revision, deprecated, parent_id, teacher_model,
                    distillation_run_id, batch_id,
                    offered_count, picked_count, reward_sum, reward_count,
                    delta_metadata, failure_streak, retrieval_weight, quarantined)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                           ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    skill.id,
                    skill.title,
                    skill.skill_type,
                    skill.principle,
                    skill.when_to_apply,
                    json.dumps(skill.task_types),
                    json.dumps(skill.source_trajectory_ids),
                    skill.source_outcome,
                    skill.confidence,
                    skill.retrieval_count,
                    skill.effectiveness_score,
                    skill.embedding_idx,
                    skill.created_at.isoformat(),
                    skill.updated_at.isoformat(),
                    skill.revision,
                    int(skill.deprecated),
                    skill.parent_id,
                    skill.teacher_model,
                    skill.distillation_run_id,
                    skill.batch_id,
                    skill.offered_count,
                    skill.picked_count,
                    skill.reward_sum,
                    skill.reward_count,
                    json.dumps(skill.delta_metadata) if skill.delta_metadata is not None else None,
                    skill.failure_streak,
                    skill.retrieval_weight,
                    int(skill.quarantined),
                ),
            )
            self._conn.commit()

            logger.debug("Stored skill %s: %s", skill.id, skill.title)
            return skill.id

    def admit_bundle(
        self,
        bundle: Any,
        embedding: Optional[np.ndarray] = None,
        *,
        trusted_key: Optional[bytes] = None,
        require_signature: bool = False,
    ) -> Any:
        """Pre-install admission gate (fail closed); additive, ``store`` is unchanged.

        Returns the AdmissionDecision; the skill is stored only when admitted.
        """
        from src.security.skillspector_admission import evaluate_bundle

        decision = evaluate_bundle(bundle, trusted_key=trusted_key, require_signature=require_signature)
        if decision.admitted:
            c = bundle["card"]
            self.store(
                Skill(id=c["id"], title=c["title"], skill_type=c["skill_type"],
                      principle=c["principle"], when_to_apply=c["when_to_apply"],
                      task_types=list(c["task_types"])),
                embedding,
            )
        else:
            logger.warning("SkillBank admission rejected: %s", decision.reasons)
        return decision

    def run_executable_hook(self, skill_id: str, hook: str, *args: Any) -> Any:
        """Run pre()/post() of an executable skill in the restricted sandbox (flag-gated)."""
        from .swm_lite import SandboxError, run_skill_hook

        skill = self.get_by_id(skill_id)
        if skill is None or skill.skill_type != _EXECUTABLE_TYPE:
            raise SandboxError(f"{skill_id} is not an executable skill")
        return run_skill_hook(skill.principle, hook, *args)

    def get_by_id(self, skill_id: str) -> Optional[Skill]:
        """Get a skill by ID."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM skills WHERE id = ?", (skill_id,)
            ).fetchone()
            if row is None:
                return None
            return self._row_to_skill(row)

    def get_skills(
        self,
        skill_type: Optional[str] = None,
        deprecated: Optional[bool] = None,
        min_confidence: Optional[float] = None,
        max_confidence: Optional[float] = None,
        min_retrieval_count: Optional[int] = None,
        max_retrieval_count: Optional[int] = None,
        min_effectiveness: Optional[float] = None,
        max_effectiveness: Optional[float] = None,
        min_age_days: Optional[int] = None,
        task_type: Optional[str] = None,
        limit: int = 100,
        exclude_quarantined: bool = False,
    ) -> List[Skill]:
        """Flexible query with filtering."""
        with self._lock:
            clauses = []
            params: list[Any] = []

            if skill_type is not None:
                clauses.append("skill_type = ?")
                params.append(skill_type)
            if deprecated is not None:
                clauses.append("deprecated = ?")
                params.append(int(deprecated))
            if min_confidence is not None:
                clauses.append("confidence >= ?")
                params.append(min_confidence)
            if max_confidence is not None:
                clauses.append("confidence <= ?")
                params.append(max_confidence)
            if min_retrieval_count is not None:
                clauses.append("retrieval_count >= ?")
                params.append(min_retrieval_count)
            if max_retrieval_count is not None:
                clauses.append("retrieval_count <= ?")
                params.append(max_retrieval_count)
            if min_effectiveness is not None:
                clauses.append("effectiveness_score >= ?")
                params.append(min_effectiveness)
            if max_effectiveness is not None:
                clauses.append("effectiveness_score <= ?")
                params.append(max_effectiveness)
            if min_age_days is not None:
                cutoff = datetime.now().isoformat()
                # SQLite date arithmetic: julianday diff
                clauses.append(
                    "julianday(?) - julianday(created_at) >= ?"
                )
                params.extend([cutoff, min_age_days])
            if task_type is not None:
                # Match skills that apply to this task type or to all ("*")
                clauses.append(
                    "(task_types LIKE ? OR task_types LIKE '%\"*\"%')"
                )
                params.append(f'%"{task_type}"%')

            if exclude_quarantined:
                clauses.append("COALESCE(quarantined, 0) = 0")

            where = " AND ".join(clauses) if clauses else "1=1"
            sql = f"SELECT * FROM skills WHERE {where} ORDER BY confidence DESC LIMIT ?"
            params.append(limit)

            rows = self._conn.execute(sql, params).fetchall()
            return [self._row_to_skill(r) for r in rows]

    def update(self, skill_id: str, **fields) -> bool:
        """
        Update specific fields on a skill.

        Args:
            skill_id: Skill to update
            **fields: Fields to update (e.g., confidence=0.8, deprecated=True)

        Returns:
            True if updated, False if skill not found
        """
        with self._lock:
            allowed = {
                "title", "principle", "when_to_apply", "task_types",
                "source_trajectory_ids", "confidence", "retrieval_count",
                "effectiveness_score", "revision", "deprecated", "parent_id",
                "distillation_run_id", "batch_id",
                "offered_count", "picked_count", "reward_sum", "reward_count",
                "delta_metadata", "failure_streak", "retrieval_weight", "quarantined",
            }
            updates = {}
            for k, v in fields.items():
                if k not in allowed:
                    raise ValueError(f"Cannot update field '{k}'")
                if k == "task_types" and isinstance(v, list):
                    v = json.dumps(v)
                elif k == "source_trajectory_ids" and isinstance(v, list):
                    v = json.dumps(v)
                elif k in ("deprecated", "quarantined") and isinstance(v, bool):
                    v = int(v)
                elif k == "delta_metadata" and isinstance(v, dict):
                    v = json.dumps(v)
                updates[k] = v

            if not updates:
                return False

            updates["updated_at"] = datetime.now().isoformat()
            set_clause = ", ".join(f"{k} = ?" for k in updates)
            params = list(updates.values()) + [skill_id]

            cursor = self._conn.execute(
                f"UPDATE skills SET {set_clause} WHERE id = ?", params
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def deprecate(self, skill_id: str) -> bool:
        """Soft-delete a skill by marking it deprecated."""
        return self.update(skill_id, deprecated=True)

    def increment_retrieval(self, skill_ids: List[str]) -> None:
        """Bulk increment retrieval_count for given skills."""
        with self._lock:
            if not skill_ids:
                return
            try:
                self._conn.executemany(
                    "UPDATE skills SET retrieval_count = retrieval_count + 1, updated_at = ? WHERE id = ?",
                    [(datetime.now().isoformat(), sid) for sid in skill_ids],
                )
                self._conn.commit()
            except sqlite3.DatabaseError as e:
                try:
                    self._conn.rollback()
                except sqlite3.Error:
                    pass
                logger.debug("Skill retrieval counter update failed: %s", e)

    # ── ICSL counters (2612.23799) ─────────────────────────────────────────
    def _bump(self, sql: str, rows: List[tuple]) -> None:
        with self._lock:
            if not rows:
                return
            try:
                self._conn.executemany(sql, rows)
                self._conn.commit()
            except sqlite3.DatabaseError as e:
                try:
                    self._conn.rollback()
                except sqlite3.Error:
                    pass
                logger.debug("ICSL counter update failed: %s", e)

    def record_offered(self, skill_ids: Sequence[str]) -> None:
        """Increment offered_count (surfaced as retrieval candidate)."""
        self._bump(
            "UPDATE skills SET offered_count = offered_count + 1 WHERE id = ?",
            [(sid,) for sid in skill_ids],
        )

    def record_picked(self, skill_ids: Sequence[str]) -> None:
        """Increment picked_count (skill actually selected/applied)."""
        self._bump(
            "UPDATE skills SET picked_count = picked_count + 1 WHERE id = ?",
            [(sid,) for sid in skill_ids],
        )

    def record_reward(self, skill_ids: Sequence[str], reward: float) -> None:
        """Add reward to reward_sum and bump reward_count; non-finite ignored."""
        try:
            r = float(reward)
        except (TypeError, ValueError):
            return
        if not math.isfinite(r):
            return
        self._bump(
            "UPDATE skills SET reward_sum = reward_sum + ?, reward_count = reward_count + 1 "
            "WHERE id = ?",
            [(r, sid) for sid in skill_ids],
        )

    @staticmethod
    def _icsl_stats_of(skill: Skill) -> Dict[str, Any]:
        return {
            "offered_count": skill.offered_count,
            "picked_count": skill.picked_count,
            "reward_sum": skill.reward_sum,
            "reward_count": skill.reward_count,
            "pick_rate": skill.pick_rate,
            "mean_reward": skill.mean_reward,
        }

    def get_icsl_stats(self, skill_id: str) -> Dict[str, Any]:
        """ICSL counters and derived rates for a skill (zeros if unknown)."""
        skill = self.get_by_id(skill_id)
        if skill is None:
            return self._icsl_stats_of(Skill(
                id=skill_id, title="", skill_type="general", principle="", when_to_apply="",
            ))
        return self._icsl_stats_of(skill)

    def identify_icsl_prune_advisory(
        self,
        *,
        min_offered: int = 5,
        max_pick_rate: float = 0.10,
        min_picked: int = 3,
        max_mean_reward: float = 0.30,
        include_deprecated: bool = False,
        pick_opportunity_measured: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Structured, read-only ICSL prune advisory (never mutates ``deprecated``).

        All-in prompt injection offers skills without any pick event, so
        offered-with-zero-picks is NOT evidence of low value. Low-pick
        decisions are refused (``low_pick_status="refused_no_pick_opportunity"``)
        when ``pick_opportunity_measured`` is False, or (when None) when the
        bank-wide total of picks is 0. Low-mean-reward needs picks, so it is
        unaffected. Live eviction requires the causal gate in
        docs/design/skillbank-icsl-causal-prune-gate-20261218.md.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM skills" + ("" if include_deprecated else " WHERE deprecated = 0")
            ).fetchall()
        skills = [self._row_to_skill(r) for r in rows]
        total_picks = sum(sk.picked_count for sk in skills)
        measured = (total_picks > 0) if pick_opportunity_measured is None else bool(pick_opportunity_measured)
        candidates: List[Dict[str, Any]] = []
        for sk in skills:
            reason = None
            if measured and sk.offered_count >= min_offered and sk.pick_rate < max_pick_rate:
                reason = "low_pick_rate"
            elif (
                sk.picked_count >= min_picked
                and sk.mean_reward is not None
                and sk.mean_reward < max_mean_reward
            ):
                reason = "low_mean_reward"
            if reason:
                candidates.append({"skill_id": sk.id, "reason": reason, **self._icsl_stats_of(sk)})
        return {
            "candidates": candidates,
            "pick_opportunity_measured": measured,
            "total_measured_picks": total_picks,
            "low_pick_status": "evaluated" if measured else "refused_no_pick_opportunity",
            "low_pick_refusal_reason": None if measured else (
                "no measured pick event (all-in prompting?); offered-with-zero-picks "
                "is not evidence of low value"
            ),
            "advisory_only": True,
            "no_live_mutation": True,
        }

    def identify_icsl_prune_candidates(
        self,
        *,
        min_offered: int = 5,
        max_pick_rate: float = 0.10,
        min_picked: int = 3,
        max_mean_reward: float = 0.30,
        include_deprecated: bool = False,
        pick_opportunity_measured: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Read-only advisory candidate list (see ``identify_icsl_prune_advisory``).

        Low-pick candidates are omitted when no pick opportunity was measured;
        use the advisory method to see the structured refusal status.
        """
        return self.identify_icsl_prune_advisory(
            min_offered=min_offered, max_pick_rate=max_pick_rate,
            min_picked=min_picked, max_mean_reward=max_mean_reward,
            include_deprecated=include_deprecated,
            pick_opportunity_measured=pick_opportunity_measured,
        )["candidates"]

    # ── Provenance, Snapshots & Transitive Rollback ───────────────────────

    def snapshot_revision(
        self,
        skill_id: str,
        *,
        reason: str = "pre_merge",
        merged_run_id: Optional[str] = None,
        merged_batch_id: Optional[str] = None,
        merged_trajectory_ids: Optional[List[str]] = None,
    ) -> Optional[int]:
        """Capture a full pre-mutation snapshot of a skill into `skill_revisions`."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM skills WHERE id = ?", (skill_id,)
            ).fetchone()
            if row is None:
                return None

            cursor = self._conn.execute(
                """INSERT INTO skill_revisions
                   (skill_id, revision, title, skill_type, principle, when_to_apply,
                    task_types, source_trajectory_ids, source_outcome, confidence,
                    retrieval_count, effectiveness_score, embedding_idx, deprecated,
                    parent_id, teacher_model, distillation_run_id, batch_id,
                    merged_run_id, merged_batch_id, merged_trajectory_ids,
                    reason, captured_at, rolled_back)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)""",
                (
                    row["id"],
                    row["revision"],
                    row["title"],
                    row["skill_type"],
                    row["principle"],
                    row["when_to_apply"],
                    row["task_types"],
                    row["source_trajectory_ids"],
                    row["source_outcome"],
                    row["confidence"],
                    row["retrieval_count"],
                    row["effectiveness_score"],
                    row["embedding_idx"],
                    row["deprecated"],
                    row["parent_id"],
                    row["teacher_model"],
                    row["distillation_run_id"],
                    row["batch_id"],
                    merged_run_id,
                    merged_batch_id,
                    json.dumps(list(merged_trajectory_ids or [])),
                    reason,
                    datetime.now().isoformat(),
                ),
            )
            self._conn.commit()
            return int(cursor.lastrowid)

    def get_revisions(
        self,
        skill_id: str,
        *,
        include_rolled_back: bool = True,
    ) -> List[Dict[str, Any]]:
        """Return revision snapshots for a skill, newest first."""
        with self._lock:
            if include_rolled_back:
                rows = self._conn.execute(
                    """SELECT * FROM skill_revisions
                       WHERE skill_id = ?
                       ORDER BY revision DESC, snapshot_id DESC""",
                    (skill_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """SELECT * FROM skill_revisions
                       WHERE skill_id = ? AND rolled_back = 0
                       ORDER BY revision DESC, snapshot_id DESC""",
                    (skill_id,),
                ).fetchall()

            out: List[Dict[str, Any]] = []
            for r in rows:
                out.append(
                    {
                        "snapshot_id": r["snapshot_id"],
                        "skill_id": r["skill_id"],
                        "revision": r["revision"],
                        "title": r["title"],
                        "skill_type": r["skill_type"],
                        "principle": r["principle"],
                        "when_to_apply": r["when_to_apply"],
                        "task_types": json.loads(r["task_types"]),
                        "source_trajectory_ids": json.loads(r["source_trajectory_ids"]),
                        "source_outcome": r["source_outcome"],
                        "confidence": r["confidence"],
                        "retrieval_count": r["retrieval_count"],
                        "effectiveness_score": r["effectiveness_score"],
                        "embedding_idx": r["embedding_idx"],
                        "deprecated": bool(r["deprecated"]),
                        "parent_id": r["parent_id"],
                        "teacher_model": r["teacher_model"],
                        "distillation_run_id": r["distillation_run_id"],
                        "batch_id": r["batch_id"],
                        "merged_run_id": r["merged_run_id"],
                        "merged_batch_id": r["merged_batch_id"],
                        "merged_trajectory_ids": json.loads(r["merged_trajectory_ids"]),
                        "reason": r["reason"],
                        "captured_at": r["captured_at"],
                        "rolled_back": bool(r["rolled_back"]),
                    }
                )
            return out

    def find_by_source_trajectory(
        self,
        task_id: str,
        *,
        include_deprecated: bool = False,
    ) -> List[Skill]:
        """Find all skills whose provenance includes exact `task_id`."""
        with self._lock:
            sql = "SELECT * FROM skills" if include_deprecated else "SELECT * FROM skills WHERE deprecated = 0"
            rows = self._conn.execute(sql).fetchall()
            matches: List[Skill] = []
            for row in rows:
                sources = json.loads(row["source_trajectory_ids"])
                if task_id in sources:
                    matches.append(self._row_to_skill(row))
            return matches

    def find_by_distillation_run(
        self,
        distillation_run_id: str,
        *,
        include_deprecated: bool = False,
    ) -> List[Skill]:
        """Find skills created by or actively merged from `distillation_run_id`."""
        with self._lock:
            created_rows = self._conn.execute(
                "SELECT * FROM skills WHERE distillation_run_id = ?",
                (distillation_run_id,),
            ).fetchall()
            merged_ids = {
                r["skill_id"]
                for r in self._conn.execute(
                    """SELECT DISTINCT skill_id FROM skill_revisions
                       WHERE merged_run_id = ? AND rolled_back = 0""",
                    (distillation_run_id,),
                ).fetchall()
            }

            seen: set[str] = set()
            results: List[Skill] = []
            for row in created_rows:
                skill = self._row_to_skill(row)
                seen.add(skill.id)
                if include_deprecated or not skill.deprecated:
                    results.append(skill)

            for sid in sorted(merged_ids):
                if sid in seen:
                    continue
                skill = self.get_by_id(sid)
                if skill is None:
                    continue
                if include_deprecated or not skill.deprecated:
                    results.append(skill)
            return results

    def find_lineage_descendants(
        self,
        root_skill_ids: List[str],
        *,
        include_deprecated: bool = True,
    ) -> List[Skill]:
        """Transitively traverse `parent_id` edges to collect all descendant skills."""
        with self._lock:
            visited: set[str] = set(root_skill_ids)
            queue: List[str] = list(root_skill_ids)
            descendants: List[Skill] = []

            while queue:
                parent_id = queue.pop(0)
                child_rows = self._conn.execute(
                    "SELECT * FROM skills WHERE parent_id = ?", (parent_id,)
                ).fetchall()
                for row in child_rows:
                    cid = row["id"]
                    if cid in visited:
                        continue
                    visited.add(cid)
                    queue.append(cid)
                    skill = self._row_to_skill(row)
                    if include_deprecated or not skill.deprecated:
                        descendants.append(skill)

            return descendants

    def _restore_skill_from_revision_row(self, snap: sqlite3.Row) -> None:
        """Restore `skills` row to a captured pre-poison `skill_revisions` row."""
        with self._lock:
            now_iso = datetime.now().isoformat()
            self._conn.execute(
                """UPDATE skills
                   SET title = ?,
                       skill_type = ?,
                       principle = ?,
                       when_to_apply = ?,
                       task_types = ?,
                       source_trajectory_ids = ?,
                       source_outcome = ?,
                       confidence = ?,
                       retrieval_count = ?,
                       effectiveness_score = ?,
                       revision = ?,
                       deprecated = ?,
                       parent_id = ?,
                       teacher_model = ?,
                       distillation_run_id = ?,
                       batch_id = ?,
                       updated_at = ?
                   WHERE id = ?""",
                (
                    snap["title"],
                    snap["skill_type"],
                    snap["principle"],
                    snap["when_to_apply"],
                    snap["task_types"],
                    snap["source_trajectory_ids"],
                    snap["source_outcome"],
                    snap["confidence"],
                    snap["retrieval_count"],
                    snap["effectiveness_score"],
                    snap["revision"],
                    snap["deprecated"],
                    snap["parent_id"],
                    snap["teacher_model"],
                    snap["distillation_run_id"],
                    snap["batch_id"],
                    now_iso,
                    snap["skill_id"],
                ),
            )
            self._conn.execute(
                """UPDATE skill_revisions
                   SET rolled_back = 1
                   WHERE skill_id = ? AND snapshot_id >= ?""",
                (snap["skill_id"], snap["snapshot_id"]),
            )

    def _cascade_deprecate_descendants(
        self,
        seed_skill_ids: List[str],
        already_handled: set[str],
    ) -> List[str]:
        """Deprecate all transitive `parent_id` descendants not yet handled."""
        with self._lock:
            cascaded: List[str] = []
            descendants = self.find_lineage_descendants(seed_skill_ids, include_deprecated=True)
            now_iso = datetime.now().isoformat()
            for desc in descendants:
                if desc.id in already_handled:
                    continue
                already_handled.add(desc.id)
                if not desc.deprecated:
                    self._conn.execute(
                        "UPDATE skills SET deprecated = 1, updated_at = ? WHERE id = ?",
                        (now_iso, desc.id),
                    )
                cascaded.append(desc.id)
            return cascaded

    def rollback_source_trajectory(
        self,
        task_id: str,
        *,
        cascade_lineage: bool = True,
    ) -> Dict[str, Any]:
        """Roll back all skills tainted by `task_id`.

        - Merged skills with a clean pre-poison snapshot in `skill_revisions`
          are restored to the latest revision that does not contain `task_id`.
        - Skills originally created from `task_id` (no clean pre-poison snapshot)
          are deprecated.
        - When `cascade_lineage=True`, all transitive `parent_id` descendants of
          affected skills are deprecated.
        """
        with self._lock:
            direct_skills = self.find_by_source_trajectory(task_id, include_deprecated=True)
            direct_ids = [s.id for s in direct_skills]
            restored_ids: List[str] = []
            deprecated_ids: List[str] = []
            restored_revisions: Dict[str, int] = {}
            now_iso = datetime.now().isoformat()

            for skill in direct_skills:
                revs = self._conn.execute(
                    """SELECT * FROM skill_revisions
                       WHERE skill_id = ? AND rolled_back = 0
                       ORDER BY revision DESC, snapshot_id DESC""",
                    (skill.id,),
                ).fetchall()
                clean_snap = None
                for rev in revs:
                    rev_sources = json.loads(rev["source_trajectory_ids"])
                    if task_id not in rev_sources:
                        clean_snap = rev
                        break

                if clean_snap is not None:
                    self._restore_skill_from_revision_row(clean_snap)
                    restored_ids.append(skill.id)
                    restored_revisions[skill.id] = int(clean_snap["revision"])
                else:
                    self._conn.execute(
                        "UPDATE skills SET deprecated = 1, updated_at = ? WHERE id = ?",
                        (now_iso, skill.id),
                    )
                    deprecated_ids.append(skill.id)

            cascaded_ids: List[str] = []
            if cascade_lineage and direct_ids:
                cascaded_ids = self._cascade_deprecate_descendants(
                    direct_ids, set(direct_ids)
                )
                deprecated_ids.extend(cascaded_ids)

            self._conn.commit()
            return {
                "scope": "trajectory",
                "target": task_id,
                "direct_skill_ids": direct_ids,
                "restored_skill_ids": restored_ids,
                "deprecated_skill_ids": deprecated_ids,
                "cascaded_skill_ids": cascaded_ids,
                "restored_revisions": restored_revisions,
            }

    def rollback_distillation_run(
        self,
        distillation_run_id: str,
        *,
        cascade_lineage: bool = True,
    ) -> Dict[str, Any]:
        """Roll back an entire distillation run (`distillation_run_id`).

        - Skills merged by `distillation_run_id` are restored to the pre-merge
          snapshot captured immediately prior to `distillation_run_id`.
        - Skills created by `distillation_run_id` are deprecated.
        - When `cascade_lineage=True`, all transitive `parent_id` descendants
          are deprecated.
        """
        with self._lock:
            direct_skills = self.find_by_distillation_run(
                distillation_run_id, include_deprecated=True
            )
            direct_ids = [s.id for s in direct_skills]
            restored_ids: List[str] = []
            deprecated_ids: List[str] = []
            restored_revisions: Dict[str, int] = {}
            now_iso = datetime.now().isoformat()

            for skill in direct_skills:
                pre_merge_snap = self._conn.execute(
                    """SELECT * FROM skill_revisions
                       WHERE skill_id = ? AND merged_run_id = ? AND rolled_back = 0
                       ORDER BY snapshot_id ASC
                       LIMIT 1""",
                    (skill.id, distillation_run_id),
                ).fetchone()

                if (
                    pre_merge_snap is not None
                    and pre_merge_snap["distillation_run_id"] != distillation_run_id
                ):
                    self._restore_skill_from_revision_row(pre_merge_snap)
                    restored_ids.append(skill.id)
                    restored_revisions[skill.id] = int(pre_merge_snap["revision"])
                else:
                    self._conn.execute(
                        "UPDATE skills SET deprecated = 1, updated_at = ? WHERE id = ?",
                        (now_iso, skill.id),
                    )
                    deprecated_ids.append(skill.id)

            cascaded_ids: List[str] = []
            if cascade_lineage and direct_ids:
                cascaded_ids = self._cascade_deprecate_descendants(
                    direct_ids, set(direct_ids)
                )
                deprecated_ids.extend(cascaded_ids)

            self._conn.commit()
            return {
                "scope": "distillation_run",
                "target": distillation_run_id,
                "direct_skill_ids": direct_ids,
                "restored_skill_ids": restored_ids,
                "deprecated_skill_ids": deprecated_ids,
                "cascaded_skill_ids": cascaded_ids,
                "restored_revisions": restored_revisions,
            }

    def rollback_skill_lineage(self, skill_id: str) -> Dict[str, Any]:
        """Deprecate a skill and all transitive `parent_id` descendants."""
        with self._lock:
            skill = self.get_by_id(skill_id)
            if skill is None:
                return {
                    "scope": "lineage",
                    "target": skill_id,
                    "direct_skill_ids": [],
                    "restored_skill_ids": [],
                    "deprecated_skill_ids": [],
                    "cascaded_skill_ids": [],
                    "restored_revisions": {},
                }

            now_iso = datetime.now().isoformat()
            self._conn.execute(
                "UPDATE skills SET deprecated = 1, updated_at = ? WHERE id = ?",
                (now_iso, skill_id),
            )
            cascaded_ids = self._cascade_deprecate_descendants([skill_id], {skill_id})
            self._conn.commit()
            return {
                "scope": "lineage",
                "target": skill_id,
                "direct_skill_ids": [skill_id],
                "restored_skill_ids": [],
                "deprecated_skill_ids": [skill_id] + cascaded_ids,
                "cascaded_skill_ids": cascaded_ids,
                "restored_revisions": {},
            }

    # ── Search ────────────────────────────────────────────────────────────

    def search_by_embedding(
        self,
        query_embedding: np.ndarray,
        k: int = 10,
        min_similarity: float = 0.3,
        exclude_deprecated: bool = True,
        *,
        rerank: bool = True,
    ) -> List[tuple[Skill, float]]:
        """
        FAISS similarity search for skills.

        Args:
            query_embedding: 1024-dim query vector
            k: Max results
            min_similarity: Cosine floor
            exclude_deprecated: Skip deprecated skills
            rerank: Allow the configured JEPA reranker to reorder cosine matches

        Returns:
            List of (Skill, cosine_similarity) in retrieval order
        """
        with self._lock:
            store = self._get_embedding_store()
            if store.count == 0:
                return []

            # Search for more than k to allow filtering
            raw_results = store.search(query_embedding, k=k * 2)

            use_jepa = rerank and features().jepa_swm_retrieval
            results = []
            for skill_id, similarity in raw_results:
                if similarity < min_similarity:
                    continue
                skill = self.get_by_id(skill_id)
                if skill is None:
                    continue
                if exclude_deprecated and skill.deprecated:
                    continue
                results.append((skill, similarity))
                if len(results) >= k and not use_jepa:
                    break

            if not use_jepa or not results:
                return results

            embeddings = []
            for skill, _ in results:
                idx = store.get_index(skill.id)
                embedding = store.get_embedding(idx) if idx is not None else None
                if embedding is None:
                    logger.warning(
                        "Missing JEPA candidate embedding for skill %s, using cosine", skill.id
                    )
                    return results[:k]
                embeddings.append(embedding)
        ranked = rerank_candidates_jepa_swm(
            results,
            query_embedding=query_embedding.reshape(-1),
            candidate_embeddings=np.stack(embeddings),
            enabled=True,
        )
        return [result for result, _ in ranked[:k]]

    def find_duplicates(
        self,
        principle_embedding: np.ndarray,
        threshold: float = 0.85,
    ) -> List[tuple[Skill, float]]:
        """
        Find skills with similar principles for deduplication.

        Args:
            principle_embedding: Embedding of the new skill's principle
            threshold: Cosine similarity threshold for "duplicate"

        Returns:
            List of (existing_skill, similarity) above threshold
        """
        return self.search_by_embedding(
            principle_embedding,
            k=5,
            min_similarity=threshold,
            exclude_deprecated=True,
            rerank=False,
        )

    # ── Statistics ────────────────────────────────────────────────────────

    def count(self, include_deprecated: bool = False) -> int:
        """Count skills."""
        with self._lock:
            if include_deprecated:
                row = self._conn.execute("SELECT COUNT(*) FROM skills").fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM skills WHERE deprecated = 0"
                ).fetchone()
            return row[0]

    def get_stats(self) -> Dict[str, Any]:
        """Aggregate statistics for diagnostics/debugger."""
        with self._lock:
            rows = self._conn.execute("""
                SELECT
                    COUNT(*) as total,
                    SUM(CASE WHEN skill_type = 'general' THEN 1 ELSE 0 END) as general,
                    SUM(CASE WHEN skill_type = 'routing' THEN 1 ELSE 0 END) as routing,
                    SUM(CASE WHEN skill_type = 'escalation' THEN 1 ELSE 0 END) as escalation,
                    SUM(CASE WHEN skill_type = 'failure_lesson' THEN 1 ELSE 0 END) as failure_lesson,
                    SUM(CASE WHEN deprecated = 1 THEN 1 ELSE 0 END) as deprecated,
                    AVG(confidence) as avg_confidence,
                    AVG(effectiveness_score) as avg_effectiveness,
                    SUM(retrieval_count) as total_retrievals,
                    MAX(updated_at) as last_updated
                FROM skills
            """).fetchone()

            return {
                "total": rows["total"],
                "general": rows["general"] or 0,
                "routing": rows["routing"] or 0,
                "escalation": rows["escalation"] or 0,
                "failure_lesson": rows["failure_lesson"] or 0,
                "deprecated": rows["deprecated"] or 0,
                "avg_confidence": round(rows["avg_confidence"] or 0.0, 3),
                "avg_effectiveness": round(rows["avg_effectiveness"] or 0.0, 3),
                "total_retrievals": rows["total_retrievals"] or 0,
                "last_updated": rows["last_updated"],
            }

    # ── Helpers ───────────────────────────────────────────────────────────

    def _row_to_skill(self, row: sqlite3.Row) -> Skill:
        """Convert a SQLite Row to a Skill dataclass."""
        keys = set(row.keys())
        return Skill(
            id=row["id"],
            title=row["title"],
            skill_type=row["skill_type"],
            principle=row["principle"],
            when_to_apply=row["when_to_apply"],
            task_types=json.loads(row["task_types"]),
            source_trajectory_ids=json.loads(row["source_trajectory_ids"]),
            source_outcome=row["source_outcome"],
            confidence=row["confidence"],
            retrieval_count=row["retrieval_count"],
            effectiveness_score=row["effectiveness_score"],
            embedding_idx=row["embedding_idx"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            revision=row["revision"],
            deprecated=bool(row["deprecated"]),
            parent_id=row["parent_id"],
            teacher_model=row["teacher_model"],
            distillation_run_id=row["distillation_run_id"] if "distillation_run_id" in keys else None,
            batch_id=row["batch_id"] if "batch_id" in keys else None,
            offered_count=(row["offered_count"] or 0) if "offered_count" in keys else 0,
            picked_count=(row["picked_count"] or 0) if "picked_count" in keys else 0,
            reward_sum=(row["reward_sum"] or 0.0) if "reward_sum" in keys else 0.0,
            reward_count=(row["reward_count"] or 0) if "reward_count" in keys else 0,
            delta_metadata=(
                json.loads(row["delta_metadata"])
                if "delta_metadata" in keys and row["delta_metadata"]
                else None
            ),
            failure_streak=(row["failure_streak"] or 0) if "failure_streak" in keys else 0,
            retrieval_weight=(
                row["retrieval_weight"]
                if "retrieval_weight" in keys and row["retrieval_weight"] is not None
                else 1.0
            ),
            quarantined=bool(row["quarantined"]) if "quarantined" in keys and row["quarantined"] else False,
        )

    def record_skill_outcome(
        self,
        skill_ids: Sequence[str],
        *,
        success: bool,
        config: Any = None,
        enabled: Optional[bool] = None,
    ) -> dict:
        """Flag-gated outcome feedback (decay / quarantine); {} when flag OFF."""
        from .delta_skill_contrastive import apply_skill_outcome_feedback

        return apply_skill_outcome_feedback(
            self, skill_ids, success=success, config=config, enabled=enabled
        )

    @staticmethod
    def generate_id(skill_type: str, seq: Optional[int] = None) -> str:
        """Generate a skill ID with type prefix."""
        prefix_map = {
            "general": "gen",
            "routing": "route",
            "escalation": "esc",
            "failure_lesson": "fail",
        }
        prefix = prefix_map.get(skill_type, "skill")
        if seq is not None:
            return f"{prefix}_{seq:03d}"
        return f"{prefix}_{uuid.uuid4().hex[:8]}"

    def close(self) -> None:
        """Close database connections."""
        with self._lock:
            if self._embedding_store is not None:
                self._embedding_store.save()
            self._conn.close()
            logger.debug("SkillBank closed")


def skill_to_memap_record(skill: Skill, enabled: Optional[bool] = None) -> Optional[Dict[str, Any]]:
    """Default-OFF adapter: expose a skill as a MemAP-lite record (action/return/label).

    Returns None unless ``ORCHESTRATOR_MEMAP_SELECTOR`` is on (or ``enabled``).
    The skill id is the stable action identity; provenance is preserved.
    """
    from .memap_selector import memap_enabled

    if not (memap_enabled() if enabled is None else enabled):
        return None
    mr = skill.mean_reward
    return {
        "action": f"skill:{skill.id}",
        "ret": float(skill.effectiveness_score if mr is None else mr),
        "admissible": skill.source_outcome != "failure" and not skill.deprecated,
        "source": ",".join(skill.source_trajectory_ids) or skill.id,
    }


def replay_icsl_prune_ab(
    records: Iterable[Dict[str, Any]],
    *,
    min_offered: int = 5,
    max_pick_rate: float = 0.10,
    min_picked: int = 3,
    max_mean_reward: float = 0.30,
) -> Dict[str, Any]:
    """Pure offline A/B replay of ICSL pruning over saved traces.

    Records are ``{"offered": [...], "picked": [...], "reward": float}``.
    Computes cumulative counters, the pruned-set candidates, and the mean
    reward over records not depending on (offered/picked) any pruned skill.
    Never touches any SkillBank.

    CAVEAT: this is DESCRIPTIVE cohort filtering, not causal eviction
    evidence. Dropping records that touched pruned skills selects a cohort
    by an outcome-correlated criterion (selection bias; no matched
    full-denominator later window). Do not use it to justify live eviction.
    """
    recs = [r for r in records]
    offered: Dict[str, int] = {}
    picked: Dict[str, int] = {}
    rsum: Dict[str, float] = {}
    rcnt: Dict[str, int] = {}

    def _reward(r: Dict[str, Any]) -> Optional[float]:
        try:
            v = float(r.get("reward"))
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) else None

    for r in recs:
        rw = _reward(r)
        for sid in r.get("offered") or []:
            offered[sid] = offered.get(sid, 0) + 1
        for sid in r.get("picked") or []:
            picked[sid] = picked.get(sid, 0) + 1
            if rw is not None:
                rsum[sid] = rsum.get(sid, 0.0) + rw
                rcnt[sid] = rcnt.get(sid, 0) + 1
    pruned = set()
    for sid in sorted(set(offered) | set(picked)):
        o, p = offered.get(sid, 0), picked.get(sid, 0)
        if o >= min_offered and p / o < max_pick_rate:
            pruned.add(sid)
        elif p >= min_picked and rcnt.get(sid, 0) > 0 and rsum[sid] / rcnt[sid] < max_mean_reward:
            pruned.add(sid)
    rewards = [(r, _reward(r)) for r in recs]
    base = [v for _, v in rewards if v is not None]
    kept = [
        v for r, v in rewards
        if v is not None and not (pruned & (set(r.get("offered") or []) | set(r.get("picked") or [])))
    ]
    base_mean = sum(base) / len(base) if base else None
    cf_mean = sum(kept) / len(kept) if kept else None
    return {
        "n_records": len(recs),
        "baseline_n": len(base),
        "baseline_mean_reward": base_mean,
        "pruned_skill_ids": sorted(pruned),
        "counterfactual_n": len(kept),
        "counterfactual_mean_reward": cf_mean,
        "delta_mean_reward": (cf_mean - base_mean) if base_mean is not None and cf_mean is not None else None,
        "no_live_mutation": True,
        "analysis_type": "descriptive_cohort_filter",
        "causal_evidence": False,
        "selection_bias_caveat": (
            "selection bias: cohort filtered by skill exposure; not matched/full-denominator; "
            "not causal evidence for eviction"
        ),
    }
