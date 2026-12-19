"""Bounded non-blocking background runner for Phase 3 optimization jobs."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

from api.core.config import settings
from api.storage.job_store import JobStore
from kinematics_core.io.ssot_loader import load_vehicle_ssot
from kinematics_core.optimizer.phase3_runner import run_phase3_optimization
from kinematics_core.schemas.optimization import (
    OptimizationJobCreate,
    OptimizationJobStatus,
)


class OptimizationJobRunner:
    """Runs Phase 3 jobs on a bounded ThreadPoolExecutor keeping FastAPI & UDP 9876 free."""

    def __init__(self, max_workers: int = 2) -> None:
        self._max_workers = max(1, int(max_workers))
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="ter-opt")
        self._cancel_events: Dict[str, threading.Event] = {}

    def submit(self, job_id: str, request: OptimizationJobCreate, db_path: Path, vehicles_dir: Path) -> None:
        ev = threading.Event()
        with self._lock:
            self._cancel_events[job_id] = ev
        self._executor.submit(self._execute, job_id, request, db_path, vehicles_dir, ev)

    def request_cancel(self, job_id: str) -> None:
        with self._lock:
            ev = self._cancel_events.get(job_id)
        if ev is not None:
            ev.set()

    def _execute(
        self,
        job_id: str,
        request: OptimizationJobCreate,
        db_path: Path,
        vehicles_dir: Path,
        cancel_event: threading.Event,
    ) -> None:
        store = JobStore(db_path)
        if cancel_event.is_set():
            store.cancel_job(job_id)
            return

        now = datetime.now(timezone.utc).isoformat()
        store.update_job_status(
            job_id,
            status=OptimizationJobStatus.RUNNING,
            progress_pct=5.0,
            message=f"Starting {request.solver_config.mode.value} solver...",
            started_at_iso=now,
        )

        def _progress(pct: float, msg: str) -> None:
            store.update_job_status(job_id, progress_pct=pct, message=msg)

        try:
            bundle = load_vehicle_ssot(vehicles_dir / request.vehicle_id)
            summary = run_phase3_optimization(
                bundle,
                request,
                cancel_event=cancel_event,
                progress_cb=_progress,
            )
            fin = datetime.now(timezone.utc).isoformat()
            if summary.cancelled or cancel_event.is_set():
                store.replace_candidates(job_id, summary.candidates)
                store.update_job_status(
                    job_id,
                    status=OptimizationJobStatus.CANCELLED,
                    finished_at_iso=fin,
                    message=summary.message,
                    current_generation=summary.iterations,
                    undefined_packaging=summary.undefined_packaging,
                )
                return

            store.replace_candidates(job_id, summary.candidates)
            best = summary.candidates[0] if summary.candidates else None
            best_summary = {
                "num_candidates": len(summary.candidates),
                "feasible_count": sum(1 for c in summary.candidates if c.feasible),
                "elapsed_s": round(summary.elapsed_s, 3),
                "iterations": summary.iterations,
                "return_status": summary.return_status,
                "primal_violation": summary.primal_violation,
                "hypervolume_2d": summary.hypervolume_2d,
                "best_candidate_id": best.candidate_id if best else None,
                "best_objectives": best.objectives if best else {},
            }
            store.update_job_status(
                job_id,
                status=OptimizationJobStatus.COMPLETED,
                progress_pct=100.0,
                current_generation=summary.iterations,
                message=summary.message,
                finished_at_iso=fin,
                best_summary=best_summary,
                undefined_packaging=summary.undefined_packaging,
            )
        except Exception as exc:
            fin = datetime.now(timezone.utc).isoformat()
            status = OptimizationJobStatus.CANCELLED if str(exc) == "cancelled" else OptimizationJobStatus.FAILED
            store.update_job_status(
                job_id,
                status=status,
                finished_at_iso=fin,
                message=f"Job {status.value}: {exc}",
                error_detail=str(exc),
            )
        finally:
            with self._lock:
                self._cancel_events.pop(job_id, None)


optimization_runner = OptimizationJobRunner(max_workers=2)
