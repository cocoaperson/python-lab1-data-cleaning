import json

import joblib
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.api.schemas import EXAMPLE
from src.models import pipeline


@pytest.fixture
def valid():
    return dict(EXAMPLE)


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    """80 synthetic rows, real LR3 preprocessing; never read the full dataset."""
    rows = []
    for i in range(80):
        row = dict(EXAMPLE)
        row.update(
            {
                "event_date": f"2014-{i % 12 + 1:02d}-{i % 25 + 1:02d}T12:00:00Z",
                "sex": "female" if i % 2 else "male",
                "decimal_latitude": 50 + i / 100,
                "decimal_longitude": 2 + i / 200,
                "seconds_since_previous": i * 30,
                "coordinate_uncertainty_in_meters": i + 1,
                "scientific_name": "Larus argentatus" if i < 40 else "Larus fuscus",
                "minimum_distance_above_surface_in_meters": None if i % 10 == 0 else i,
            }
        )
        properties = json.loads(row["dynamic_properties"])
        properties["device_info_serial"] = 800 + i % 10
        row["dynamic_properties"] = json.dumps(properties)
        rows.append(row)
    frame = pd.DataFrame(rows)
    features_path = tmp_path / "features.parquet"
    model_path = tmp_path / "classifier.joblib"
    importance_path = tmp_path / "importance.json"
    frame.to_parquet(features_path, index=False)
    model = pipeline(RandomForestClassifier(n_estimators=5, max_depth=3, random_state=42))
    model.fit(frame[list(EXAMPLE)], frame.scientific_name)
    joblib.dump(model, model_path)
    importance_path.write_text(
        json.dumps(
            [
                {"feature": f"feature_{i}", "importance": (10 - i) / 100, "std": 0.01}
                for i in range(10)
            ]
        ),
        encoding="utf-8",
    )
    for key, value in {
        "FEATURES_PATH": features_path,
        "MODEL_PATH": model_path,
        "IMPORTANCE_PATH": importance_path,
    }.items():
        monkeypatch.setenv(key, str(value))
    return {
        "model": model_path,
        "features": features_path,
        "importance": importance_path,
        "frame": frame,
    }
