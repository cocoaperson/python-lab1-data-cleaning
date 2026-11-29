"""Network adapter independent of Tkinter and of all server modules."""

from urllib.parse import quote, urlsplit

import httpx


class ApiError(Exception):
    """A short message that can safely be shown in the window."""


class ApiClient:
    def __init__(self, base_url="http://127.0.0.1:8000", timeout=8.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method, path, **kwargs):
        try:
            parsed = urlsplit(self.base_url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise ValueError
            if parsed.username or parsed.password:
                raise ValueError
            response = httpx.request(
                method, self.base_url + path, timeout=self.timeout, trust_env=False, **kwargs
            )
        except httpx.TimeoutException:
            raise ApiError(
                f"Сервер {self.base_url} не ответил за {self.timeout:g} с. "
                "Повторите запрос или проверьте журнал сервера."
            ) from None
        except (httpx.InvalidURL, ValueError):
            raise ApiError(
                "Неверный API_URL. Укажите http://127.0.0.1:8000 "
                "и перезапустите окно; см. README, раздел Запуск."
            ) from None
        except httpx.RequestError:
            raise ApiError(
                f"Сервер {self.base_url} недоступен. Запустите сервис; см. README, раздел Запуск."
            ) from None
        try:
            payload = response.json()
        except ValueError:
            raise ApiError(
                f"Сервер {self.base_url} вернул не JSON (HTTP "
                f"{response.status_code}). Проверьте API_URL."
            ) from None
        if response.status_code >= 400:
            detail = payload.get("detail", "Запрос отклонён") if isinstance(payload, dict) else ""
            if isinstance(detail, list):
                fields = [
                    ".".join(map(str, item.get("loc", ["body"])[1:])) or "запись" for item in detail
                ]
                detail = "Неверные поля: " + ", ".join(dict.fromkeys(fields))
            raise ApiError(f"Ошибка {response.status_code}: {detail}")
        return payload

    def health(self):
        return self._request("GET", "/health")

    def group_stats(self, name):
        return self._request("GET", f"/groups/{quote(name, safe='')}/stats")

    def top_features(self, limit=10):
        return self._request("GET", "/features/top", params={"limit": limit})

    def predict(self, payload):
        return self._request("POST", "/predict", json=payload)
