import ast
from pathlib import Path

import httpx
import pytest

from src.desktop.client import ApiClient, ApiError


def test_http_success_and_encoded_group(monkeypatch):
    seen = []

    def request(method, url, **kwargs):
        seen.append((url, kwargs))
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(httpx, "request", request)
    client = ApiClient()
    assert client.health() == {"ok": True}
    client.group_stats("Larus argentatus")
    assert "Larus%20argentatus" in seen[-1][0]
    assert seen[0][1]["timeout"] == 8
    assert seen[0][1]["trust_env"] is False


@pytest.mark.parametrize(
    "exception,fragment",
    [
        (httpx.ConnectError("offline"), "http://127.0.0.1:8000 недоступен"),
        (httpx.ReadTimeout("slow"), "не ответил за 8 с"),
        (httpx.RemoteProtocolError("broken"), "README"),
    ],
)
def test_network_failures(monkeypatch, exception, fragment):
    def request(*args, **kwargs):
        raise exception

    monkeypatch.setattr(httpx, "request", request)
    with pytest.raises(ApiError, match=fragment):
        ApiClient().health()


def test_invalid_url():
    with pytest.raises(ApiError, match="Неверный API_URL"):
        ApiClient("bad-address").health()


def test_validation_fields(monkeypatch):
    monkeypatch.setattr(
        httpx,
        "request",
        lambda *a, **k: httpx.Response(
            422, json={"detail": [{"loc": ["body", "decimal_latitude"]}]}
        ),
    )
    with pytest.raises(ApiError, match="422: Неверные поля: decimal_latitude"):
        ApiClient().predict({})


def test_non_json(monkeypatch):
    monkeypatch.setattr(httpx, "request", lambda *a, **k: httpx.Response(502, text="<html>"))
    with pytest.raises(ApiError, match="не JSON"):
        ApiClient().health()


def test_desktop_has_no_model_imports():
    root = Path(__file__).resolve().parents[1] / "src/desktop"
    forbidden = ("pandas", "sklearn", "joblib", "src.api", "src.features", "src.models")
    for file in root.glob("*.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else []
            )
            assert not any(
                name == bad or name.startswith(bad + ".") for name in names for bad in forbidden
            )
