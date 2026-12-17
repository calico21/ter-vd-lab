"""Domain adaptation head (6-scalar track/vehicle calibration vector)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, Sequence, Tuple
import json
from pathlib import Path
import numpy as np


@dataclass
class TrackAdaptationHead:
    """
    Six-scalar transferability head lambda_track identifiable in seconds
    on any vehicle or track surface without retraining the neural residual.

    Order: [lambda_mux, lambda_muy, lambda_kx, lambda_ky, lambda_mz, lambda_therm]
    """

    lambda_mux: float = 1.0
    lambda_muy: float = 1.0
    lambda_kx: float = 1.0
    lambda_ky: float = 1.0
    lambda_mz: float = 1.0
    lambda_therm: float = 1.0

    @classmethod
    def field_names(cls) -> Tuple[str, ...]:
        return (
            "lambda_mux",
            "lambda_muy",
            "lambda_kx",
            "lambda_ky",
            "lambda_mz",
            "lambda_therm",
        )

    def as_vector(self) -> np.ndarray:
        return np.array(
            [
                float(self.lambda_mux),
                float(self.lambda_muy),
                float(self.lambda_kx),
                float(self.lambda_ky),
                float(self.lambda_mz),
                float(self.lambda_therm),
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_vector(cls, vec: Sequence[float]) -> "TrackAdaptationHead":
        if len(vec) != 6:
            raise ValueError(f"Expected 6 scalars for TrackAdaptationHead, got {len(vec)}")
        return cls(
            lambda_mux=float(vec[0]),
            lambda_muy=float(vec[1]),
            lambda_kx=float(vec[2]),
            lambda_ky=float(vec[3]),
            lambda_mz=float(vec[4]),
            lambda_therm=float(vec[5]),
        )

    def to_dict(self) -> Dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrackAdaptationHead":
        return cls(
            lambda_mux=float(data.get("lambda_mux", 1.0)),
            lambda_muy=float(data.get("lambda_muy", 1.0)),
            lambda_kx=float(data.get("lambda_kx", 1.0)),
            lambda_ky=float(data.get("lambda_ky", 1.0)),
            lambda_mz=float(data.get("lambda_mz", 1.0)),
            lambda_therm=float(data.get("lambda_therm", 1.0)),
        )

    def save_json(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "TrackAdaptationHead":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
