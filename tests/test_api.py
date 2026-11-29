import json

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app


def test_health(api_env):
    with TestClient(create_app()) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["model_loaded"] is True
    assert body["rows"] == 80
    assert body["status"] == "ok"
    assert body["model_version"].startswith("lr3-rf-")


def test_group_stats(api_env):
    with TestClient(create_app()) as client:
        response = client.get("/groups/Larus argentatus/stats")
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 40
    assert body["median"] == 20
    assert body["mean"] == 20
    assert body["missing_share"] == 0.1


def test_group_unknown(api_env):
    with TestClient(create_app()) as client:
        response = client.get("/groups/unknown/stats")
    assert response.status_code == 404


def test_top_limit(api_env):
    with TestClient(create_app()) as client:
        response = client.get("/features/top?limit=5")
        assert response.status_code == 200
        assert len(response.json()) == 5
        assert response.json()[0]["importance"] == 0.1
        for limit in (0, -1, 11, "abc"):
            assert client.get(f"/features/top?limit={limit}").status_code == 422


def test_predict_ok(api_env, valid):
    with TestClient(create_app()) as client:
        response = client.post("/predict", json=valid)
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["prediction"], str)
    assert set(body["probabilities"]) == {"Larus argentatus", "Larus fuscus"}
    assert sum(body["probabilities"].values()) == pytest.approx(1, abs=1e-6)
    assert body["prediction"] == max(body["probabilities"], key=body["probabilities"].get)


@pytest.mark.parametrize(
    "patch",
    [
        {"coordinate_uncertainty_in_meters": -1},
        {"decimal_latitude": "abc"},
        {"decimal_latitude": 91},
        {"decimal_longitude": -181},
        {"extra": 1},
        {"sex": "other"},
        {"event_date": "not-a-date"},
        {"event_date": "2014-06-15"},
        {"seconds_since_previous": -3},
        {"dynamic_properties": "{}"},
        {"sampling_effort": '{"seconds_since_last_occurrence":-1}'},
        {"sampling_effort": '{"seconds_since_last_occurrence":1,"extra":2}'},
    ],
)
def test_predict_invalid(api_env, valid, patch):
    with TestClient(create_app()) as client:
        response = client.post("/predict", json={**valid, **patch})
    assert response.status_code == 422


def test_predict_no_model(api_env, valid):
    api_env["model"].unlink()
    with TestClient(create_app()) as client:
        assert client.get("/health").json()["model_loaded"] is False
        response = client.post("/predict", json=valid)
        assert client.get("/groups/Larus fuscus/stats").status_code == 200
    assert response.status_code == 503
    assert "README" in response.json()["detail"]


def test_dates_and_preserved_json(api_env, valid):
    from src.api.schemas import PredictIn

    text = valid["dynamic_properties"]
    assert PredictIn(**valid).dynamic_properties == text
    properties = json.loads(text)
    properties["tracking_started_at"] = "2015-01-01"
    valid["dynamic_properties"] = json.dumps(properties)
    with TestClient(create_app()) as client:
        assert client.post("/predict", json=valid).status_code == 422


def test_missing_features_and_importance(api_env, valid):
    api_env["features"].unlink()
    api_env["importance"].unlink()
    with TestClient(create_app()) as client:
        body = client.get("/health").json()
        assert body["rows"] == 0 and body["status"] == "degraded"
        assert client.get("/groups/Larus fuscus/stats").status_code == 503
        assert client.get("/features/top").status_code == 503
        assert client.post("/predict", json=valid).status_code == 200


def test_files_loaded_once(api_env, monkeypatch, valid):
    with TestClient(create_app()) as client:

        def forbidden(*args, **kwargs):
            raise AssertionError("Artifact read during request")

        monkeypatch.setattr("src.api.service.joblib.load", forbidden)
        monkeypatch.setattr("src.api.service.pd.read_parquet", forbidden)
        for _ in range(2):
            assert client.get("/health").status_code == 200
            assert client.get("/groups/Larus fuscus/stats").status_code == 200
            assert client.post("/predict", json=valid).status_code == 200


def test_error_does_not_expose_traceback(api_env, monkeypatch, valid):
    app = create_app()
    with TestClient(app) as client:

        def fail(*args):
            raise RuntimeError("private implementation detail")

        monkeypatch.setattr(app.state.service.model, "predict_proba", fail)
        response = client.post("/predict", json=valid)
    assert response.status_code == 500
    assert "private" not in response.text and "Traceback" not in response.text


def test_all_missing_target_is_null(api_env):
    frame = api_env["frame"]
    frame["minimum_distance_above_surface_in_meters"] = float("nan")
    frame.to_parquet(api_env["features"], index=False)
    with TestClient(create_app()) as client:
        body = client.get("/groups/Larus argentatus/stats").json()
    assert body["mean"] is None and body["median"] is None and body["missing_share"] == 1
