"""SQLite (WAL) job & experiment index (`outputs/lab_index.db`)."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from kinematics_core.schemas.optimization import (
    OptimizationCandidate,
    OptimizationJobCreate,
    OptimizationJobRecord,
    OptimizationJobStatus,
)

_PHASE3_COLUMNS: Dict[str, str] = {
    "mode": "TEXT",
    "seed": "INTEGER",
    "current_generation": "INTEGER NOT NULL DEFAULT 0",
    "best_summary_json": "TEXT NOT NULL DEFAULT '{}'",
    "undefined_packaging_json": "TEXT NOT NULL DEFAULT '[]'",
    "error_detail": "TEXT",
    "started_at_iso": "TEXT",
    "finished_at_iso": "TEXT",
    "synthetic_preview": "INTEGER NOT NULL DEFAULT 0",
}


class JobStore:
    """SQLite WAL store for optimization_jobs, optimization_candidates, montecarlo_runs, activity_log."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS optimization_jobs (
                    job_id TEXT PRIMARY KEY,
                    vehicle_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at_iso TEXT NOT NULL,
                    updated_at_iso TEXT NOT NULL,
                    progress_pct REAL NOT NULL DEFAULT 0.0,
                    message TEXT,
                    request_json TEXT NOT NULL,
                    mode TEXT,
                    seed INTEGER,
                    current_generation INTEGER NOT NULL DEFAULT 0,
                    best_summary_json TEXT NOT NULL DEFAULT '{}',
                    undefined_packaging_json TEXT NOT NULL DEFAULT '[]',
                    error_detail TEXT,
                    started_at_iso TEXT,
                    finished_at_iso TEXT,
                    synthetic_preview INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS optimization_candidates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL REFERENCES optimization_jobs(job_id) ON DELETE CASCADE,
                    candidate_id TEXT NOT NULL,
                    candidate_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS montecarlo_runs (
                    run_id TEXT PRIMARY KEY,
                    vehicle_id TEXT NOT NULL,
                    created_at_iso TEXT NOT NULL,
                    result_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS activity_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at_iso TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    details_json TEXT NOT NULL
                );
                """
            )
            # Safe schema migration for existing SQLite databases created prior to Phase 3
            existing = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(optimization_jobs)").fetchall()
            }
            for col_name, col_def in _PHASE3_COLUMNS.items():
                if col_name not in existing:
                    conn.execute(f"ALTER TABLE optimization_jobs ADD COLUMN {col_name} {col_def}")

    def mark_interrupted_jobs_failed(self) -> int:
        """Mark any job left in `running` after an abrupt shutdown as `failed`."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE optimization_jobs
                SET status = ?, updated_at_iso = ?, finished_at_iso = ?,
                    message = ?, error_detail = ?
                WHERE status = ?
                """,
                (
                    OptimizationJobStatus.FAILED.value,
                    now,
                    now,
                    "Interrupted by server restart",
                    "Server restarted while job was running",
                    OptimizationJobStatus.RUNNING.value,
                ),
            )
            return int(cur.rowcount or 0)

    def log_activity(self, actor: str, action: str, details: Dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO activity_log (created_at_iso, actor, action, details_json) VALUES (?, ?, ?, ?)",
                (now, actor, action, json.dumps(details)),
            )

    def create_job(
        self,
        req: OptimizationJobCreate,
        *,
        status: OptimizationJobStatus = OptimizationJobStatus.QUEUED,
        message: Optional[str] = None,
    ) -> OptimizationJobRecord:
        job_id = f"opt_{uuid.uuid4().hex[:12]}"
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO optimization_jobs
                (job_id, vehicle_id, label, tags_json, status, created_at_iso, updated_at_iso,
                 progress_pct, message, request_json, mode, seed, synthetic_preview)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    job_id,
                    req.vehicle_id,
                    req.label,
                    json.dumps(req.tags),
                    status.value,
                    now,
                    now,
                    0.0,
                    message,
                    req.model_dump_json(),
                    req.solver_config.mode.value,
                    int(req.solver_config.seed),
                ),
            )
        self.log_activity("api", "create_optimization_job", {"job_id": job_id, "vehicle_id": req.vehicle_id, "mode": req.solver_config.mode.value})
        return self.get_job(job_id)

    def update_job_status(
        self,
        job_id: str,
        *,
        status: Optional[OptimizationJobStatus] = None,
        progress_pct: Optional[float] = None,
        current_generation: Optional[int] = None,
        message: Optional[str] = None,
        error_detail: Optional[str] = None,
        started_at_iso: Optional[str] = None,
        finished_at_iso: Optional[str] = None,
        best_summary: Optional[Dict[str, Any]] = None,
        undefined_packaging: Optional[List[str]] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        sets: List[str] = ["updated_at_iso = ?"]
        vals: List[Any] = [now]
        if status is not None:
            sets.append("status = ?")
            vals.append(status.value)
        if progress_pct is not None:
            sets.append("progress_pct = ?")
            vals.append(float(progress_pct))
        if current_generation is not None:
            sets.append("current_generation = ?")
            vals.append(int(current_generation))
        if message is not None:
            sets.append("message = ?")
            vals.append(message)
        if error_detail is not None:
            sets.append("error_detail = ?")
            vals.append(error_detail)
        if started_at_iso is not None:
            sets.append("started_at_iso = ?")
            vals.append(started_at_iso)
        if finished_at_iso is not None:
            sets.append("finished_at_iso = ?")
            vals.append(finished_at_iso)
        if best_summary is not None:
            sets.append("best_summary_json = ?")
            vals.append(json.dumps(best_summary))
        if undefined_packaging is not None:
            sets.append("undefined_packaging_json = ?")
            vals.append(json.dumps(undefined_packaging))
        vals.append(job_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE optimization_jobs SET {', '.join(sets)} WHERE job_id = ?", tuple(vals))

    def replace_candidates(self, job_id: str, candidates: List[OptimizationCandidate]) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM optimization_candidates WHERE job_id = ?", (job_id,))
            for c in candidates:
                conn.execute(
                    "INSERT INTO optimization_candidates (job_id, candidate_id, candidate_json) VALUES (?, ?, ?)",
                    (job_id, c.candidate_id, c.model_dump_json()),
                )

    def add_candidates(self, job_id: str, candidates: List[OptimizationCandidate]) -> None:
        with self._connect() as conn:
            for c in candidates:
                conn.execute(
                    "INSERT INTO optimization_candidates (job_id, candidate_id, candidate_json) VALUES (?, ?, ?)",
                    (job_id, c.candidate_id, c.model_dump_json()),
                )

    def get_job(self, job_id: str) -> OptimizationJobRecord:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM optimization_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None:
                raise FileNotFoundError(f"Optimization job '{job_id}' not found")
            cand_rows = conn.execute(
                "SELECT candidate_json FROM optimization_candidates WHERE job_id = ? ORDER BY id ASC",
                (job_id,),
            ).fetchall()

        candidates = [
            OptimizationCandidate(**json.loads(cr["candidate_json"])) for cr in cand_rows
        ]
        keys = set(row.keys())
        return OptimizationJobRecord(
            job_id=row["job_id"],
            vehicle_id=row["vehicle_id"],
            label=row["label"],
            tags=json.loads(row["tags_json"]),
            status=OptimizationJobStatus(row["status"]),
            created_at_iso=row["created_at_iso"],
            updated_at_iso=row["updated_at_iso"],
            progress_pct=float(row["progress_pct"]),
            message=row["message"],
            mode=row["mode"] if "mode" in keys else None,
            seed=row["seed"] if "seed" in keys else None,
            current_generation=int(row["current_generation"]) if "current_generation" in keys else 0,
            error_detail=row["error_detail"] if "error_detail" in keys else None,
            started_at_iso=row["started_at_iso"] if "started_at_iso" in keys else None,
            finished_at_iso=row["finished_at_iso"] if "finished_at_iso" in keys else None,
            best_summary=json.loads(row["best_summary_json"]) if "best_summary_json" in keys and row["best_summary_json"] else {},
            undefined_packaging_constraints=json.loads(row["undefined_packaging_json"]) if "undefined_packaging_json" in keys and row["undefined_packaging_json"] else [],
            synthetic_preview=bool(row["synthetic_preview"]) if "synthetic_preview" in keys else False,
            request=OptimizationJobCreate(**json.loads(row["request_json"])),
            candidates=candidates,
        )

    def list_jobs(
        self,
        *,
        vehicle_id: Optional[str] = None,
        status: Optional[OptimizationJobStatus] = None,
        tag: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[OptimizationJobRecord]:
        clauses: List[str] = []
        params: List[Any] = []
        if vehicle_id:
            clauses.append("vehicle_id = ?")
            params.append(vehicle_id)
        if status:
            clauses.append("status = ?")
            params.append(status.value)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT job_id FROM optimization_jobs {where} ORDER BY created_at_iso DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()

        jobs = [self.get_job(r["job_id"]) for r in rows]
        if tag:
            jobs = [j for j in jobs if tag in j.tags]
        return jobs

    def cancel_job(self, job_id: str) -> OptimizationJobRecord:
        job = self.get_job(job_id)
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE optimization_jobs
                SET status = ?, updated_at_iso = ?, finished_at_iso = ?, message = ?
                WHERE job_id = ?
                """,
                (OptimizationJobStatus.CANCELLED.value, now, now, "Cancelled by user", job_id),
            )
        self.log_activity("api", "cancel_optimization_job", {"job_id": job_id})
        return self.get_job(job.job_id)
