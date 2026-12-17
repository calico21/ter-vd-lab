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


class JobStore:
    """SQLite WAL store for optimization_jobs, optimization_candidates, montecarlo_runs, activity_log."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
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
                    request_json TEXT NOT NULL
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
                (job_id, vehicle_id, label, tags_json, status, created_at_iso, updated_at_iso, progress_pct, message, request_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                ),
            )
        self.log_activity("api", "create_optimization_job", {"job_id": job_id, "vehicle_id": req.vehicle_id})
        return self.get_job(job_id)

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
                "UPDATE optimization_jobs SET status = ?, updated_at_iso = ?, message = ? WHERE job_id = ?",
                (OptimizationJobStatus.CANCELLED.value, now, "Cancelled by user", job_id),
            )
        self.log_activity("api", "cancel_optimization_job", {"job_id": job_id})
        return self.get_job(job.job_id)
