"""Deterministic SHA-256 disk cache keyed by vehicle SSOT hash + query parameters."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

from api.core.config import settings


def compute_cache_key(
    namespace: str,
    vehicle_sha256: str,
    params: Dict[str, Any],
) -> str:
    """Compute deterministic SHA-256 hex digest from namespace, vehicle hash, and JSON params."""
    canonical_params = json.dumps(params, sort_keys=True, separators=(",", ":"))
    payload = f"{namespace}|{vehicle_sha256}|{canonical_params}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def get_cached_json(cache_key: str, *, cache_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    root = cache_dir or settings.cache_dir
    fpath = root / f"{cache_key}.json"
    if not fpath.is_file():
        return None
    return json.loads(fpath.read_text(encoding="utf-8"))


def set_cached_json(
    cache_key: str,
    payload: Dict[str, Any],
    *,
    cache_dir: Optional[Path] = None,
) -> Path:
    root = cache_dir or settings.cache_dir
    root.mkdir(parents=True, exist_ok=True)
    fpath = root / f"{cache_key}.json"
    tmp = root / f"{cache_key}.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(fpath)
    return fpath
