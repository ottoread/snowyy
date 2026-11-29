"""Small HTTP helper with retries, shared by every data source."""

from __future__ import annotations

import time
from typing import Any

import requests

USER_AGENT = "powder-forecast/0.1 (research project)"
RETRY_STATUSES = {429, 500, 502, 503, 504}


def get(
    url: str, params: dict[str, Any] | None = None, *, retries: int = 4, timeout: float = 90.0
) -> requests.Response:
    """GET a URL, retrying with exponential backoff on transient errors."""
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(
                url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT}
            )
            if resp.status_code in RETRY_STATUSES:
                raise requests.HTTPError(f"{resp.status_code} from {resp.url}", response=resp)
            resp.raise_for_status()
            return resp
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status is not None and status not in RETRY_STATUSES:
                raise
            last_error = e
            time.sleep(2**attempt)
    raise RuntimeError(f"GET failed after {retries} attempts: {url}") from last_error


def get_json(url: str, params: dict[str, Any] | None = None, **kw) -> Any:
    return get(url, params, **kw).json()


def get_bytes(url: str, params: dict[str, Any] | None = None, **kw) -> bytes:
    return get(url, params, **kw).content
