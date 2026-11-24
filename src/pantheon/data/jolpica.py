
"""Cached, rate-limited access to the Jolpica F1 API."""

import hashlib
import json
import logging
import sys
import tempfile
import time

from enum import Enum
from pathlib import Path

import requests


LOGGER = logging.getLogger(__name__)


# ------------------------------------------------------------------
# API defaults
# ------------------------------------------------------------------

JOLPICA_BASE = "https://api.jolpi.ca/ergast/f1"

JOLPICA_USER_AGENT = (
    "F1Pantheon/2.1 "
    f"Python/{sys.version_info.major}.{sys.version_info.minor}"
)

JOLPICA_PAGE_LIMIT = 100
MIN_LIVE_REQUEST_INTERVAL = 8.0
REQUEST_TIMEOUT = 60.0
MAX_ATTEMPTS = 13


# ------------------------------------------------------------------
# Retrieval modes and exceptions
# ------------------------------------------------------------------

class CacheMode(str, Enum):
    OFFLINE = "offline"
    CACHED = "cached"
    REFRESH = "refresh"


class OfflineCacheMiss(FileNotFoundError):
    """A required JSON page is unavailable in offline mode."""


class JolpicaRequestError(RuntimeError):
    """A Jolpica request exhausted its permitted attempts."""


# ------------------------------------------------------------------
# Cache naming and storage
# ------------------------------------------------------------------

def cache_filename(
    endpoint: str,
    offset: int = 0,
    limit: int = JOLPICA_PAGE_LIMIT,
) -> str:
    """Generate a notebook-compatible JSON cache filename."""

    endpoint = endpoint.strip("/")

    identity = f"{endpoint}|{offset}|{limit}"

    digest = hashlib.sha1(
        identity.encode("utf-8")
    ).hexdigest()[:12]

    readable = endpoint.replace("/", "__")

    return f"{readable}__offset_{offset}__{digest}.json"


def _write_json_atomic(path: Path, payload: dict) -> None:
    """Write a JSON response without exposing a partial cache file."""

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as f:
            temporary_path = Path(f.name)
            json.dump(payload, f)

        temporary_path.replace(path)

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


# ------------------------------------------------------------------
# Rate-limit helpers
# ------------------------------------------------------------------

def _parse_retry_after(response) -> float | None:
    """Interpret a numeric Retry-After header."""

    value = response.headers.get("Retry-After")

    if value is None:
        return None

    try:
        return max(float(value), 1.0)

    except (TypeError, ValueError):
        return None


def _parse_rate_limit_reset(response) -> float | None:
    """Interpret reset headers as timestamps or remaining seconds."""

    possible_headers = [
        "X-RateLimit-Reset",
        "RateLimit-Reset",
        "X-Ratelimit-Reset",
    ]

    now = time.time()

    for header in possible_headers:
        value = response.headers.get(header)

        if value is None:
            continue

        try:
            x = float(value)

        except (TypeError, ValueError):
            continue

        if x > now:
            return max(x - now, 1.0)

        if 0 < x < 86400:
            return x

    return None


def _rate_limit_delay(
    response,
    consecutive_429s: int,
) -> float:
    """Calculate a conservative delay after HTTP 429."""

    retry_after = _parse_retry_after(response)

    if retry_after is not None:
        return retry_after + 1.0

    reset_delay = _parse_rate_limit_reset(response)

    if reset_delay is not None:
        return reset_delay + 2.0

    return min(600.0, 60.0 * consecutive_429s)


def _retry_delay(failures: int) -> float:
    """Calculate the retry delay for transient failures."""

    return min(120.0, 2.0 ** min(failures, 6))


# ------------------------------------------------------------------
# Jolpica API client
# ------------------------------------------------------------------

class JolpicaClient:
    """Retrieve and cache unmodified Jolpica JSON responses."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        mode: CacheMode = CacheMode.CACHED,
        base_url: str = JOLPICA_BASE,
        page_limit: int = JOLPICA_PAGE_LIMIT,
        min_request_interval: float = MIN_LIVE_REQUEST_INTERVAL,
        timeout: float = REQUEST_TIMEOUT,
        max_attempts: int = MAX_ATTEMPTS,
        session: requests.Session | None = None,
    ):
        self.cache_dir = Path(cache_dir).resolve()
        self.json_cache_dir = self.cache_dir / "json"

        self.mode = CacheMode(mode)
        self.base_url = base_url.rstrip("/")
        self.page_limit = int(page_limit)
        self.min_request_interval = float(min_request_interval)
        self.timeout = float(timeout)
        self.max_attempts = int(max_attempts)

        if self.page_limit < 1:
            raise ValueError("page_limit must be positive.")

        if self.max_attempts < 1:
            raise ValueError("max_attempts must be positive.")

        if self.min_request_interval < 0:
            raise ValueError(
                "min_request_interval cannot be negative."
            )

        if self.timeout <= 0:
            raise ValueError("timeout must be positive.")

        self._owns_session = session is None

        self.session = (
            session if session is not None
            else requests.Session()
        )

        self.session.headers.update(
            {"User-Agent": JOLPICA_USER_AGENT}
        )

        self._last_live_request = None

    # --------------------------------------------------------------
    # Session lifecycle
    # --------------------------------------------------------------

    def close(self) -> None:
        """Close the HTTP session if owned by this client."""

        if self._owns_session:
            self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    # --------------------------------------------------------------
    # Cache paths and retrieval policy
    # --------------------------------------------------------------

    def cache_path(
        self,
        endpoint: str,
        *,
        offset: int = 0,
        limit: int | None = None,
    ) -> Path:

        limit = self.page_limit if limit is None else int(limit)

        return self.json_cache_dir / cache_filename(
            endpoint,
            offset,
            limit,
        )

    def _resolve_mode(
        self,
        mode: CacheMode | None,
    ) -> CacheMode:

        # An offline client cannot be overridden into network mode.
        if self.mode == CacheMode.OFFLINE:
            return CacheMode.OFFLINE

        return self.mode if mode is None else CacheMode(mode)

    # --------------------------------------------------------------
    # Request pacing
    # --------------------------------------------------------------

    def _wait_for_request_interval(self) -> None:

        if self._last_live_request is None:
            return

        elapsed = time.monotonic() - self._last_live_request

        remaining = self.min_request_interval - elapsed

        if remaining > 0:
            time.sleep(remaining)

    # --------------------------------------------------------------
    # Single-page retrieval
    # --------------------------------------------------------------

    def get(
        self,
        endpoint: str,
        *,
        offset: int = 0,
        limit: int | None = None,
        mode: CacheMode | None = None,
    ) -> dict:
        """Retrieve a single cached or live JSON page."""

        endpoint = endpoint.strip("/")
        offset = int(offset)
        limit = self.page_limit if limit is None else int(limit)

        if not endpoint:
            raise ValueError("endpoint cannot be empty.")

        if offset < 0:
            raise ValueError("offset cannot be negative.")

        if limit < 1:
            raise ValueError("limit must be positive.")

        effective_mode = self._resolve_mode(mode)

        path = self.cache_path(
            endpoint,
            offset=offset,
            limit=limit,
        )

        if (
            effective_mode != CacheMode.REFRESH
            and path.is_file()
        ):
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)

        if effective_mode == CacheMode.OFFLINE:
            raise OfflineCacheMiss(
                f"Offline Jolpica cache miss: {path}"
            )

        payload = self._request(
            endpoint,
            offset=offset,
            limit=limit,
        )

        _write_json_atomic(path, payload)

        return payload

    # --------------------------------------------------------------
    # Network retrieval
    # --------------------------------------------------------------

    def _request(
        self,
        endpoint: str,
        *,
        offset: int,
        limit: int,
    ) -> dict:

        url = f"{self.base_url}/{endpoint}/"

        params = {
            "limit": limit,
            "offset": offset,
        }

        consecutive_429s = 0
        other_failures = 0
        last_error = None

        for attempt in range(1, self.max_attempts + 1):

            self._wait_for_request_interval()

            try:
                response = self.session.get(
                    url,
                    params=params,
                    timeout=self.timeout,
                )

            except requests.RequestException as exc:
                consecutive_429s = 0
                other_failures += 1
                last_error = exc
                delay = _retry_delay(other_failures)

            else:
                status = response.status_code

                if status == 429:
                    consecutive_429s += 1

                    delay = _rate_limit_delay(
                        response,
                        consecutive_429s,
                    )

                    last_error = requests.HTTPError(
                        "Jolpica rate limit exceeded.",
                        response=response,
                    )

                elif 500 <= status < 600:
                    consecutive_429s = 0
                    other_failures += 1
                    delay = _retry_delay(other_failures)

                    last_error = requests.HTTPError(
                        f"Jolpica server error: {status}",
                        response=response,
                    )

                else:
                    consecutive_429s = 0

                    # Permanent HTTP errors propagate immediately.
                    response.raise_for_status()

                    try:
                        payload = response.json()

                        if (
                            not isinstance(payload, dict)
                            or not isinstance(
                                payload.get("MRData"), dict
                            )
                        ):
                            raise ValueError(
                                "Invalid Jolpica JSON response."
                            )

                    except ValueError as exc:
                        other_failures += 1
                        last_error = exc
                        delay = _retry_delay(other_failures)

                    else:
                        return payload

            finally:
                self._last_live_request = time.monotonic()

            if attempt < self.max_attempts:
                LOGGER.warning(
                    "Jolpica request failed: endpoint=%s, "
                    "offset=%d, attempt=%d/%d, "
                    "retrying in %.1fs",
                    endpoint,
                    offset,
                    attempt,
                    self.max_attempts,
                    delay,
                )

                time.sleep(delay)

        raise JolpicaRequestError(
            f"Jolpica request failed after "
            f"{self.max_attempts} attempts: "
            f"{endpoint}, offset={offset}"
        ) from last_error

    # --------------------------------------------------------------
    # Paginated retrieval
    # --------------------------------------------------------------

    def pages(
        self,
        endpoint: str,
        *,
        mode: CacheMode | None = None,
    ) -> list[dict]:
        """Retrieve every JSON page for an endpoint."""

        pages = []
        offset = 0

        while True:
            payload = self.get(
                endpoint,
                offset=offset,
                limit=self.page_limit,
                mode=mode,
            )

            pages.append(payload)

            mr = payload["MRData"]

            total = int(mr.get("total", 0))

            returned_limit = max(
                int(mr.get("limit", self.page_limit)),
                1,
            )

            if offset + returned_limit >= total:
                break

            offset += returned_limit

        return pages
