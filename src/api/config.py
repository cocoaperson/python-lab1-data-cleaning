"""Read paths at startup so tests and launchers can supply their own files."""

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    features_path: Path
    model_path: Path
    importance_path: Path

    @classmethod
    def from_env(cls):
        def path(key, default):
            value = Path(os.environ.get(key, default)).expanduser()
            return value if value.is_absolute() else ROOT / value

        return cls(
            path("FEATURES_PATH", "data/processed/features.parquet"),
            path("MODEL_PATH", "models/classifier.joblib"),
            path("IMPORTANCE_PATH", "models/importance.json"),
        )
