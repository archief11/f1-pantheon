
"""Regression tests for the unified Jolpica API client."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

from pantheon.data.jolpica import (
    CacheMode,
    JolpicaClient,
    JolpicaRequestError,
    OfflineCacheMiss,
    cache_filename,
)


ROOT = Path(__file__).resolve().parents[1]

REFERENCE_CACHE = (
    ROOT
    / "benchmarks"
    / "v2.2-live-r21"
    / "jolpica_cache"
)


# ------------------------------------------------------------------
# Test helpers
# ------------------------------------------------------------------

def make_payload(
    total=1,
    limit=100,
    offset=0,
):
    """Construct a minimal Jolpica-compatible response."""

    return {
        "MRData": {
            "total": str(total),
            "limit": str(limit),
            "offset": str(offset),
            "RaceTable": {
                "Races": []
            },
        }
    }


def make_response(
    status=200,
    payload=None,
    headers=None,
):
    """Construct a mocked HTTP response."""

    response = Mock(spec=requests.Response)

    response.status_code = status
    response.headers = headers or {}

    response.json.return_value = (
        payload if payload is not None
        else make_payload()
    )

    if status >= 400:
        response.raise_for_status.side_effect = (
            requests.HTTPError(
                f"HTTP {status}",
                response=response,
            )
        )

    return response


def write_cache(
    client,
    endpoint,
    payload,
    offset=0,
    limit=None,
):
    """Populate a temporary JSON cache."""

    path = client.cache_path(
        endpoint,
        offset=offset,
        limit=limit,
    )

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f)

    return path


@pytest.fixture
def session():
    session = Mock(spec=requests.Session)
    session.headers = {}

    session.get.side_effect = AssertionError(
        "Unexpected network request."
    )

    return session


@pytest.fixture(autouse=True)
def disable_real_network(monkeypatch):
    """Prevent all real requests during this test module."""

    def blocked_request(*args, **kwargs):
        raise AssertionError(
            "Real network access is forbidden in Jolpica tests."
        )

    monkeypatch.setattr(
        requests.sessions.Session,
        "request",
        blocked_request,
    )


@pytest.fixture
def client(tmp_path, session):
    return JolpicaClient(
        tmp_path,
        session=session,
        min_request_interval=0,
        max_attempts=3,
    )


@pytest.fixture
def mocked_sleep(monkeypatch):
    sleep = Mock()

    monkeypatch.setattr(
        "pantheon.data.jolpica.time.sleep",
        sleep,
    )

    return sleep


# ------------------------------------------------------------------
# Cache naming and configuration
# ------------------------------------------------------------------

def test_reference_cache_filename():
    assert cache_filename("2025/races") == (
        "2025__races__offset_0__dafdb8fe553d.json"
    )


def test_cache_filename_normalisation():
    assert (
        cache_filename("/2025/races/")
        == cache_filename("2025/races")
    )


def test_cache_filename_distinguishes_pages():
    filenames = {
        cache_filename("2025/results", offset=0),
        cache_filename("2025/results", offset=100),
        cache_filename("2025/results", limit=50),
        cache_filename("2026/results", offset=0),
    }

    assert len(filenames) == 4


def test_cache_path(client, tmp_path):
    expected = (
        tmp_path
        / "json"
        / cache_filename("2025/races")
    )

    assert client.cache_path("2025/races") == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"page_limit": 0},
        {"max_attempts": 0},
        {"min_request_interval": -1},
        {"timeout": 0},
    ],
)
def test_invalid_client_configuration(tmp_path, kwargs):
    with pytest.raises(ValueError):
        JolpicaClient(tmp_path, **kwargs)


@pytest.mark.parametrize(
    "endpoint, kwargs",
    [
        ("", {}),
        ("2025/races", {"offset": -1}),
        ("2025/races", {"limit": 0}),
    ],
)
def test_invalid_request_arguments(
    client,
    endpoint,
    kwargs,
):
    with pytest.raises(ValueError):
        client.get(endpoint, **kwargs)


# ------------------------------------------------------------------
# Cache retrieval modes
# ------------------------------------------------------------------

def test_offline_cache_hit(tmp_path, session):
    client = JolpicaClient(
        tmp_path,
        mode=CacheMode.OFFLINE,
        session=session,
    )

    payload = make_payload()

    write_cache(client, "2025/races", payload)

    assert client.get("2025/races") == payload

    session.get.assert_not_called()


def test_offline_cache_miss(tmp_path, session):
    client = JolpicaClient(
        tmp_path,
        mode=CacheMode.OFFLINE,
        session=session,
    )

    with pytest.raises(OfflineCacheMiss):
        client.get("2025/races")

    session.get.assert_not_called()

    assert not client.json_cache_dir.exists()


def test_offline_mode_cannot_be_overridden(
    tmp_path,
    session,
):
    client = JolpicaClient(
        tmp_path,
        mode=CacheMode.OFFLINE,
        session=session,
    )

    payload = make_payload()

    write_cache(client, "2025/races", payload)

    assert client.get(
        "2025/races",
        mode=CacheMode.REFRESH,
    ) == payload

    with pytest.raises(OfflineCacheMiss):
        client.get(
            "2026/races",
            mode=CacheMode.REFRESH,
        )

    session.get.assert_not_called()


def test_cached_mode_reuses_existing_page(client, session):
    payload = make_payload()

    write_cache(client, "2025/races", payload)

    assert client.get("2025/races") == payload

    session.get.assert_not_called()


def test_cached_mode_downloads_missing_page(client, session):
    payload = make_payload()

    session.get.side_effect = None
    session.get.return_value = make_response(
        payload=payload
    )

    actual = client.get("2025/races")

    assert actual == payload

    session.get.assert_called_once_with(
        "https://api.jolpi.ca/ergast/f1/2025/races/",
        params={
            "limit": 100,
            "offset": 0,
        },
        timeout=60.0,
    )

    path = client.cache_path("2025/races")

    assert path.is_file()

    with path.open("r", encoding="utf-8") as f:
        assert json.load(f) == payload


def test_refresh_mode_replaces_existing_page(client, session):
    old_payload = make_payload(total=1)
    new_payload = make_payload(total=2)

    path = write_cache(
        client,
        "2025/races",
        old_payload,
    )

    session.get.side_effect = None
    session.get.return_value = make_response(
        payload=new_payload
    )

    actual = client.get(
        "2025/races",
        mode=CacheMode.REFRESH,
    )

    assert actual == new_payload

    with path.open("r", encoding="utf-8") as f:
        assert json.load(f) == new_payload

    session.get.assert_called_once()


def test_failed_refresh_preserves_existing_cache(
    client,
    session,
):
    old_payload = make_payload()

    path = write_cache(
        client,
        "2025/races",
        old_payload,
    )

    session.get.side_effect = None
    session.get.return_value = make_response(status=404)

    with pytest.raises(requests.HTTPError):
        client.get(
            "2025/races",
            mode=CacheMode.REFRESH,
        )

    with path.open("r", encoding="utf-8") as f:
        assert json.load(f) == old_payload


# ------------------------------------------------------------------
# Pagination
# ------------------------------------------------------------------

def test_single_page_pagination(client, session):
    payload = make_payload(total=24)

    write_cache(client, "2025/races", payload)

    assert client.pages("2025/races") == [payload]

    session.get.assert_not_called()


def test_multiple_page_pagination(client, session):
    expected = []

    for offset in [0, 100, 200]:
        payload = make_payload(
            total=250,
            offset=offset,
        )

        write_cache(
            client,
            "2025/results",
            payload,
            offset=offset,
        )

        expected.append(payload)

    assert client.pages("2025/results") == expected

    session.get.assert_not_called()


def test_pagination_uses_returned_limit(client, session):
    expected = []

    for offset in [0, 50, 100]:
        payload = make_payload(
            total=125,
            limit=50,
            offset=offset,
        )

        write_cache(
            client,
            "2025/results",
            payload,
            offset=offset,
            limit=100,
        )

        expected.append(payload)

    assert client.pages("2025/results") == expected

    session.get.assert_not_called()


def test_empty_endpoint_pagination(client, session):
    payload = make_payload(total=0)

    write_cache(client, "2025/results", payload)

    assert client.pages("2025/results") == [payload]

    session.get.assert_not_called()


# ------------------------------------------------------------------
# HTTP errors and retries
# ------------------------------------------------------------------

def test_permanent_http_error_is_not_retried(
    client,
    session,
    mocked_sleep,
):
    session.get.side_effect = None
    session.get.return_value = make_response(status=404)

    with pytest.raises(requests.HTTPError):
        client.get("2025/races")

    assert session.get.call_count == 1

    mocked_sleep.assert_not_called()


def test_server_error_is_retried(
    client,
    session,
    mocked_sleep,
):
    payload = make_payload()

    session.get.side_effect = [
        make_response(status=503),
        make_response(payload=payload),
    ]

    assert client.get("2025/races") == payload

    assert session.get.call_count == 2

    mocked_sleep.assert_called_once_with(2.0)


def test_timeout_is_retried(
    client,
    session,
    mocked_sleep,
):
    payload = make_payload()

    session.get.side_effect = [
        requests.Timeout("Test timeout"),
        make_response(payload=payload),
    ]

    assert client.get("2025/races") == payload

    assert session.get.call_count == 2

    mocked_sleep.assert_called_once_with(2.0)


def test_rate_limit_retry_after(
    client,
    session,
    mocked_sleep,
):
    payload = make_payload()

    session.get.side_effect = [
        make_response(
            status=429,
            headers={"Retry-After": "10"},
        ),
        make_response(payload=payload),
    ]

    assert client.get("2025/races") == payload

    assert session.get.call_count == 2

    mocked_sleep.assert_called_once_with(11.0)


def test_rate_limit_fallback_delay(
    client,
    session,
    mocked_sleep,
):
    session.get.side_effect = [
        make_response(status=429),
        make_response(status=429),
        make_response(),
    ]

    client.get("2025/races")

    assert session.get.call_count == 3

    delays = [
        call.args[0]
        for call in mocked_sleep.call_args_list
    ]

    assert delays == [60.0, 120.0]


@pytest.mark.parametrize("status", [429, 500, 503])
def test_retry_budget_is_bounded(
    client,
    session,
    mocked_sleep,
    status,
):
    session.get.side_effect = None
    session.get.return_value = make_response(status=status)

    with pytest.raises(JolpicaRequestError):
        client.get("2025/races")

    assert session.get.call_count == 3
    assert mocked_sleep.call_count == 2

    assert not client.cache_path("2025/races").exists()


def test_invalid_json_response_is_retried(
    client,
    session,
    mocked_sleep,
):
    invalid = make_response()
    invalid.json.side_effect = ValueError("Invalid JSON")

    payload = make_payload()

    session.get.side_effect = [
        invalid,
        make_response(payload=payload),
    ]

    assert client.get("2025/races") == payload

    assert session.get.call_count == 2


def test_invalid_payload_is_not_cached(
    client,
    session,
    mocked_sleep,
):
    session.get.side_effect = None
    session.get.return_value = make_response(
        payload={"unexpected": "response"}
    )

    with pytest.raises(JolpicaRequestError):
        client.get("2025/races")

    assert not client.cache_path("2025/races").exists()


# ------------------------------------------------------------------
# Atomic writes and session lifecycle
# ------------------------------------------------------------------

def test_atomic_write_leaves_no_temporary_files(
    client,
    session,
):
    session.get.side_effect = None
    session.get.return_value = make_response()

    client.get("2025/races")

    files = list(client.json_cache_dir.iterdir())

    assert files == [
        client.cache_path("2025/races")
    ]


def test_atomic_write_failure_preserves_cache(
    client,
    session,
    monkeypatch,
):
    old_payload = make_payload(total=1)

    path = write_cache(
        client,
        "2025/races",
        old_payload,
    )

    session.get.side_effect = None
    session.get.return_value = make_response(
        payload=make_payload(total=2)
    )

    def failed_dump(*args, **kwargs):
        raise OSError("Simulated write failure")

    monkeypatch.setattr(
        "pantheon.data.jolpica.json.dump",
        failed_dump,
    )

    with pytest.raises(OSError):
        client.get(
            "2025/races",
            mode=CacheMode.REFRESH,
        )

    with path.open("r", encoding="utf-8") as f:
        assert json.load(f) == old_payload

    assert list(path.parent.iterdir()) == [path]


def test_external_session_is_not_closed(client, session):
    client.close()

    session.close.assert_not_called()


def test_owned_session_is_closed(tmp_path, monkeypatch):
    owned_session = Mock(spec=requests.Session)
    owned_session.headers = {}

    monkeypatch.setattr(
        "pantheon.data.jolpica.requests.Session",
        lambda: owned_session,
    )

    with JolpicaClient(tmp_path):
        pass

    owned_session.close.assert_called_once()


# ------------------------------------------------------------------
# Frozen Round 21 cache regression tests
# ------------------------------------------------------------------

@pytest.mark.skipif(
    not REFERENCE_CACHE.is_dir(),
    reason="Local Round 21 Jolpica cache unavailable",
)
@pytest.mark.parametrize(
    "year, directory, resource, expected_pages, expected_total",
    [
        (2025, "2025", "races", 1, 24),
        (2025, "2025", "results", 5, 479),
        (2025, "2025", "qualifying", 5, 479),
        (2026, "2026_live", "races", 1, 23),
        (2026, "2026_live", "results", 5, 462),
        (2026, "2026_live", "qualifying", 5, 457),
    ],
)
def test_frozen_season_cache(
    year,
    directory,
    resource,
    expected_pages,
    expected_total,
    session,
):
    with JolpicaClient(
        REFERENCE_CACHE / directory,
        mode=CacheMode.OFFLINE,
        session=session,
    ) as client:

        pages = client.pages(f"{year}/{resource}")

        assert len(pages) == expected_pages

        for page in pages:
            assert (
                int(page["MRData"]["total"])
                == expected_total
            )

    session.get.assert_not_called()


# ------------------------------------------------------------------
# Request pacing and rate-limit reset headers
# ------------------------------------------------------------------

def test_minimum_request_interval(
    tmp_path,
    session,
    monkeypatch,
    mocked_sleep,
):
    client = JolpicaClient(
        tmp_path,
        session=session,
        min_request_interval=8.0,
    )

    client._last_live_request = 100.0

    monkeypatch.setattr(
        "pantheon.data.jolpica.time.monotonic",
        lambda: 103.0,
    )

    client._wait_for_request_interval()

    mocked_sleep.assert_called_once_with(5.0)


def test_elapsed_request_interval(
    tmp_path,
    session,
    monkeypatch,
    mocked_sleep,
):
    client = JolpicaClient(
        tmp_path,
        session=session,
        min_request_interval=8.0,
    )

    client._last_live_request = 100.0

    monkeypatch.setattr(
        "pantheon.data.jolpica.time.monotonic",
        lambda: 109.0,
    )

    client._wait_for_request_interval()

    mocked_sleep.assert_not_called()


def test_first_request_has_no_delay(
    tmp_path,
    session,
    mocked_sleep,
):
    client = JolpicaClient(
        tmp_path,
        session=session,
        min_request_interval=8.0,
    )

    client._wait_for_request_interval()

    mocked_sleep.assert_not_called()


def test_rate_limit_reset_timestamp(
    client,
    session,
    monkeypatch,
    mocked_sleep,
):
    monkeypatch.setattr(
        "pantheon.data.jolpica.time.time",
        lambda: 1700000000.0,
    )

    session.get.side_effect = [
        make_response(
            status=429,
            headers={
                "X-RateLimit-Reset": "1700000030"
            },
        ),
        make_response(),
    ]

    client.get("2025/races")

    mocked_sleep.assert_called_once_with(32.0)


def test_rate_limit_reset_seconds(
    client,
    session,
    mocked_sleep,
):
    session.get.side_effect = [
        make_response(
            status=429,
            headers={
                "RateLimit-Reset": "30"
            },
        ),
        make_response(),
    ]

    client.get("2025/races")

    mocked_sleep.assert_called_once_with(32.0)


def test_invalid_rate_limit_headers(
    client,
    session,
    mocked_sleep,
):
    session.get.side_effect = [
        make_response(
            status=429,
            headers={
                "Retry-After": "invalid",
                "X-RateLimit-Reset": "invalid",
            },
        ),
        make_response(),
    ]

    client.get("2025/races")

    mocked_sleep.assert_called_once_with(60.0)

