"""API tests for the NV Maser shim FastAPI server: one trained default server.

The server is started the way a real one starts (see tests/_api_helpers.py).
Tests that need a server of their own are in tests/test_api_startup.py,
because only one can be alive at a time.
"""
from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator
from importlib.metadata import version as installed_version
from pathlib import Path

import numpy as np
import pytest
from starlette.testclient import TestClient

from nv_maser.api import server
from nv_maser.config import SimConfig
from nv_maser.physics.environment import FieldEnvironment

from ._api_helpers import (
    B0,
    GRID,
    NUM_COILS,
    make_field,
    payload,
    refill_rate_limit_bucket,
    serving,
    sha256,
    train_checkpoint,
)


@pytest.fixture(autouse=True)
def _full_rate_limit_bucket():
    refill_rate_limit_bucket()


# ---------------------------------------------------------------------------
# Shared server: a trained default checkpoint (module scope → one startup)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def workdir(tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("served")
    train_checkpoint(directory)
    return directory


@pytest.fixture(scope="module")
def client(workdir) -> Iterator[TestClient]:
    with serving(workdir) as c:
        yield c


@pytest.fixture(scope="module")
def training_fields() -> np.ndarray:
    """Fields drawn from the distribution the controller is trained on."""
    config = SimConfig()
    config.disturbance.seed = 3
    fields, _ = FieldEnvironment(config).generate_training_data(12)
    return fields


# ---------------------------------------------------------------------------
# /health tests
# ---------------------------------------------------------------------------

def test_health_status_ok(client):
    """GET /health returns HTTP 200 and status == 'ok'."""
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_health_model_loaded(client):
    """GET /health reports model_loaded == True once a checkpoint is served."""
    r = client.get("/health")
    assert r.json()["model_loaded"] is True


def test_health_grid_size(client):
    """GET /health reports the SimConfig default grid size."""
    r = client.get("/health")
    assert r.json()["grid_size"] == GRID


def test_health_identifies_the_loaded_checkpoint(client, workdir):
    """/health says that weights were loaded, and which file they are."""
    body = client.get("/health").json()
    assert body["checkpoint_loaded"] is True
    assert body["checkpoint_sha256"] == sha256(workdir / "checkpoints" / "best.pt")


# ---------------------------------------------------------------------------
# /shim tests — happy path
# ---------------------------------------------------------------------------

def test_shim_valid_request(client):
    """POST /shim with a uniform field at B0 returns HTTP 200."""
    r = client.post("/shim", json=make_field())
    assert r.status_code == 200
    body = r.json()
    assert "currents" in body
    assert "inference_ms" in body


def test_shim_currents_shape(client):
    """POST /shim returns exactly 8 current values (num_coils default)."""
    r = client.post("/shim", json=make_field())
    assert r.status_code == 200
    assert len(r.json()["currents"]) == NUM_COILS


def test_shim_currents_range(client):
    """Each current must be within ±max_current_amps (tanh * max_current_amps)."""
    max_c = SimConfig().coils.max_current_amps
    r = client.post("/shim", json=make_field())
    assert r.status_code == 200
    for amp in r.json()["currents"]:
        assert -max_c <= amp <= max_c, f"Current {amp} out of ±{max_c} A range"


def test_shim_inference_ms_positive(client):
    """inference_ms must be a positive number."""
    r = client.post("/shim", json=make_field())
    assert r.status_code == 200
    assert r.json()["inference_ms"] > 0


def test_shim_response_schema(client):
    """All expected keys are present in the ShimResponse."""
    expected_keys = {
        "currents",
        "corrected_field_variance",
        "distorted_field_variance",
        "improvement_factor",
        "inference_ms",
    }
    r = client.post("/shim", json=make_field())
    assert r.status_code == 200
    assert expected_keys <= set(r.json().keys())


def test_shim_reports_the_legacy_masing_metric_and_no_snr(client, training_fields):
    """cooperativity, gain_budget and masing are those of the environment for
    the corrected field; snr_db stays in the schema and is always null (the
    report has had no signal chain behind it since the hub cut)."""
    env = FieldEnvironment(SimConfig())
    for field in (np.full((GRID, GRID), B0), training_fields[0]):
        r = client.post("/shim", json=payload(field))
        assert r.status_code == 200, r.text
        body = r.json()
        currents = np.asarray(body["currents"], dtype=np.float32)
        corrected = np.asarray(field, dtype=np.float64) + np.asarray(
            env.coils.compute_field(currents), dtype=np.float64
        )
        report = env.compute_uniformity_metric(corrected)
        assert body["gain_budget"] == pytest.approx(report.gain_budget, rel=1e-9)
        assert body["cooperativity"] == pytest.approx(report.cooperativity, rel=1e-9)
        assert body["masing"] is (report.cooperativity > 1.0)
        assert body["snr_db"] is None
        assert body["cooperativity"] > 0


def test_the_masing_flag_of_shim_is_the_cooperativity_criterion():
    """The legacy code has two masing criteria; /shim answers with
    cooperativity > 1 and not with the gain-budget flag of the report. A
    checkerboard that puts the gain budget between the two thresholds (about
    0.44 and 0.5 with the defaults) tells them apart: the fields the other
    test posts lie on the same side of both."""
    config = SimConfig()
    env = FieldEnvironment(config)
    rows, cols = np.indices((GRID, GRID))
    pattern = np.where((rows + cols) % 2 == 0, 1.0, -1.0)
    # 1/gain_budget - 1 is proportional to the field spread: one trial gives the scale.
    trial = env.compute_uniformity_metric(B0 + 1e-6 * pattern).gain_budget
    amplitude = 1e-6 * (1.0 / 0.47 - 1.0) / (1.0 / trial - 1.0)
    field = B0 + amplitude * pattern

    report = env.compute_uniformity_metric(field)
    assert 0.45 < report.gain_budget < 0.49, "premise: between the two thresholds"
    assert report.masing is False and report.cooperativity > 1.0, "premise: they disagree"
    metrics = server._compute_physics_metrics(env, field)
    assert metrics["masing"] is True
    assert metrics["cooperativity"] == report.cooperativity
    assert metrics["gain_budget"] == report.gain_budget


def test_shim_accepts_every_field_of_the_training_distribution(client, training_fields):
    """The plausibility bound must not reject what the controller was trained on.

    Replaces a test that posted N(0, 0.1 T) noise around zero, a field that
    cannot occur next to the magnet, and expected 200.
    """
    for field in training_fields:
        r = client.post("/shim", json=payload(field))
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["distorted_field_variance"] > 0
        assert body["improvement_factor"] is None or body["improvement_factor"] >= 0.0


def test_shim_accepts_the_largest_disturbance_the_generator_can_produce(client):
    """Every mode at full amplitude and in phase (25 mT on 50 mT by default)."""
    disturbance = SimConfig().disturbance
    worst = disturbance.num_modes * disturbance.max_amplitude_tesla
    for sign in (1.0, -1.0):
        field = np.full((GRID, GRID), B0)
        field[10, 10] = B0 + sign * worst
        assert client.post("/shim", json=payload(field)).status_code == 200


def test_field_statistics_use_the_numbers_that_were_sent(client):
    """The field is read as float64, which float32 cannot stand in for.

    Near 50 mT the spacing of float32 is 3.7 nT. A checkerboard of B0 +/- 1 nT
    has a variance of (1 nT)^2. Read as float32 the pattern is lost (both
    values round to the same number) and what comes out is rounding noise,
    55 times too large when this test was written.
    """
    ripple = 1e-9
    board = np.where(np.indices((GRID, GRID)).sum(axis=0) % 2, 1.0, -1.0)
    r = client.post("/shim", json=payload(B0 + ripple * board))
    assert r.status_code == 200, r.text
    # abs=0: the default absolute tolerance of approx (1e-12) is a million
    # times larger than the 1e-18 expected here and would accept 0.
    assert r.json()["distorted_field_variance"] == pytest.approx(ripple**2, rel=1e-3, abs=0)


def test_shim_reads_json_integers_as_numbers(client):
    """JSON has one number type: 1 is the number 1 (tesla), not a boolean."""
    r = client.post("/shim", json=make_field(value=1))
    assert r.status_code == 422  # parsed as 1 T, which is out of range
    assert "tesla" in r.json()["detail"]


# ---------------------------------------------------------------------------
# /shim tests — error handling
# ---------------------------------------------------------------------------

def test_shim_wrong_shape_422(client):
    """POST /shim with a field of half the grid size returns HTTP 422."""
    r = client.post("/shim", json=make_field(rows=GRID // 2, cols=GRID // 2))
    assert r.status_code == 422


def test_oversized_field_dimension_422(client):
    """POST /shim with one row too many (wrong outer dimension) → 422."""
    r = client.post("/shim", json=make_field(rows=GRID + 1, cols=GRID))
    assert r.status_code == 422


def test_ragged_field_422(client):
    payload = make_field()
    payload["distorted_field"][5] = payload["distorted_field"][5][:-1]
    assert client.post("/shim", json=payload).status_code == 422


def test_nan_field_422(client):
    """POST /shim with a 64×64 field containing NaN → 422.

    Uses allow_nan=True + raw content because Python's json.dumps raises
    ValueError for NaN by default, but json.loads (server-side) accepts the
    bare NaN token, so our server-side isfinite check must catch it.
    """
    field = np.full((GRID, GRID), B0).tolist()
    field[0][0] = float("nan")
    raw = json.dumps({"distorted_field": field}, allow_nan=True).encode()
    r = client.post(
        "/shim", content=raw, headers={"Content-Type": "application/json"}
    )
    assert r.status_code == 422


# Each of these was answered with HTTP 200 and a set of coil currents.
IMPLAUSIBLE_FIELDS = {
    "alternating +-1e30 T": np.where(np.indices((GRID, GRID)).sum(axis=0) % 2, 1e30, -1e30),
    "map sent in microtesla": np.full((GRID, GRID), B0 * 1e6) + np.linspace(-5, 5, GRID),
    "map sent in millitesla": np.full((GRID, GRID), B0 * 1e3),
    "map sent in gauss": np.full((GRID, GRID), B0 * 1e4),
    "deviation map centred on zero": np.linspace(-1e-4, 1e-4, GRID * GRID).reshape(GRID, GRID),
    "all-zero field": np.zeros((GRID, GRID)),
    "one wild pixel": np.where(np.arange(GRID * GRID).reshape(GRID, GRID) == 77, 60 * B0, B0),
}


@pytest.mark.parametrize("name", sorted(IMPLAUSIBLE_FIELDS))
def test_shim_rejects_physically_impossible_field(client, name):
    r = client.post("/shim", json=payload(IMPLAUSIBLE_FIELDS[name]))
    assert r.status_code == 422, f"{name}: {r.text[:200]}"
    detail = r.json()["detail"]
    assert "tesla" in detail  # the expected unit
    assert f"B0 = {B0 * 1e3:.4g} mT" in detail  # the field the server expects


def test_shim_range_error_quotes_the_range_that_was_received(client):
    """The message says how many values are out of range and what arrived."""
    field = np.full((GRID, GRID), B0)
    field[0, 0], field[3, 4] = 12.5, -3.0  # tesla: both far outside
    r = client.post("/shim", json=payload(field))
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert f"2 of {GRID * GRID} values are outside that range" in detail
    assert "(received -3 T to 12.5 T)" in detail


@pytest.mark.parametrize(
    ("name", "value"),
    [("booleans", True), ("numeric strings", "0.05"), ("nulls", None)],
)
def test_shim_rejects_values_that_are_not_numbers(client, name, value):
    """`true` was read as 1.0 T and "0.05" as 0.05 T."""
    r = client.post("/shim", json={"distorted_field": [[value] * GRID] * GRID})
    assert r.status_code == 422, name


def test_shim_errors_are_counted(client):
    def errors() -> int:
        text = client.get("/metrics").text
        return int(re.search(r"^nv_maser_shim_errors_total (\d+)$", text, re.M).group(1))

    before = errors()
    client.post("/shim", json=payload(np.zeros((GRID, GRID))))
    assert errors() == before + 1


# ---------------------------------------------------------------------------
# Security hardening tests
# ---------------------------------------------------------------------------

def test_security_headers_present(client):
    """GET /health response includes X-Content-Type-Options: nosniff."""
    r = client.get("/health")
    assert r.headers.get("x-content-type-options") == "nosniff"


def _csp(response) -> dict[str, list[str]]:
    policy: dict[str, list[str]] = {}
    for directive in response.headers["content-security-policy"].split(";"):
        name, *sources = directive.split()
        policy[name] = sources
    return policy


def _allows(policy: dict[str, list[str]], directive: str, url: str) -> bool:
    sources = policy.get(directive, policy.get("default-src", []))
    origin = "/".join(url.split("/")[:3])
    return origin in sources


@pytest.mark.parametrize("path", ["/docs", "/redoc"])
def test_api_docs_page_is_not_blocked_by_its_own_csp(client, path):
    """Swagger UI and ReDoc load from a CDN that the policy did not allow.

    A browser applied `script-src 'self' 'unsafe-inline'` and showed a blank
    page. Every external script, stylesheet and image the page references must
    be allowed by the policy sent with it.
    """
    r = client.get(path)
    assert r.status_code == 200
    policy = _csp(r)
    html = r.text
    scripts = re.findall(r'<script[^>]+src="(https?://[^"]+)"', html)
    links = re.findall(r"<link[^>]+>", html)
    styles, icons = [], []
    for link in links:
        href = re.search(r'href="(https?://[^"]+)"', link)
        if href is None:
            continue
        (icons if "icon" in link else styles).append(href.group(1))
    assert scripts, "expected the page to load its viewer from a CDN"
    blocked = (
        [u for u in scripts if not _allows(policy, "script-src", u)]
        + [u for u in styles if not _allows(policy, "style-src", u)]
        + [u for u in icons if not _allows(policy, "img-src", u)]
    )
    assert not blocked, f"{path} loads assets its CSP blocks: {blocked}"
    if re.search(r"<script>\s*\S", html):
        assert "'unsafe-inline'" in policy["script-src"]


@pytest.mark.parametrize("path", ["/health", "/ui", "/info", "/metrics", "/openapi.json"])
def test_other_pages_keep_the_strict_csp(client, path):
    r = client.get(path)
    assert r.status_code == 200
    assert r.headers["content-security-policy"] == (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'"
    )


def test_body_over_one_megabyte_is_rejected_with_413(client):
    body = b'{"distorted_field": [[' + b"0" * 1_500_000 + b"]]}"
    r = client.post("/shim", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_chunked_body_over_one_megabyte_is_rejected_with_413(client):
    """Without Content-Length the limit is enforced on the bytes received."""
    def chunks():
        for _ in range(15):
            yield b"0" * 100_000

    r = client.post("/shim", content=chunks(), headers={"Content-Type": "application/json"})
    assert r.status_code == 413


# ---------------------------------------------------------------------------
# API key
# ---------------------------------------------------------------------------

class TestApiKey:
    KEY = "correct-horse-battery-staple"

    @pytest.fixture
    def secured(self, client, monkeypatch):
        """The shared server, with a key configured for this test."""
        monkeypatch.setattr(server, "_API_KEY", self.KEY)
        return client

    def test_no_key_is_401(self, secured):
        assert secured.post("/shim", json=make_field()).status_code == 401

    def test_wrong_key_is_401(self, secured):
        r = secured.post("/shim", json=make_field(), headers={"X-API-Key": "nope"})
        assert r.status_code == 401

    def test_right_key_is_200(self, secured):
        r = secured.post("/shim", json=make_field(), headers={"X-API-Key": self.KEY})
        assert r.status_code == 200

    def test_reload_needs_the_key_too(self, secured):
        assert secured.post("/reload").status_code == 401
        assert secured.post("/reload", headers={"X-API-Key": self.KEY}).status_code == 200

    def test_open_endpoints_need_no_key(self, secured):
        for path in ("/health", "/info", "/metrics", "/ui"):
            assert secured.get(path).status_code == 200

    @pytest.mark.parametrize("wire", [b"k\xe9y", "kéy".encode(), b"\xff\xfe"])
    def test_non_ascii_key_is_401_not_500(self, secured, wire):
        """secrets.compare_digest raised TypeError on a non-ASCII str.

        A server answered that with HTTP 500; this in-process client re-raises
        the TypeError instead, which fails the test just the same.
        """
        r = secured.post("/shim", json=make_field(), headers={"X-API-Key": wire})
        assert r.status_code == 401

    def test_non_ascii_configured_key_is_accepted_as_utf8(self, secured, monkeypatch):
        monkeypatch.setattr(server, "_API_KEY", "schlüssel-π")
        good = secured.post(
            "/shim", json=make_field(), headers={"X-API-Key": "schlüssel-π".encode()}
        )
        bad = secured.post(
            "/shim", json=make_field(), headers={"X-API-Key": "schlussel-π".encode()}
        )
        assert (good.status_code, bad.status_code) == (200, 401)


# ---------------------------------------------------------------------------
# /metrics tests
# ---------------------------------------------------------------------------

def test_metrics_endpoint_ok(client):
    """GET /metrics returns HTTP 200."""
    r = client.get("/metrics")
    assert r.status_code == 200


def test_metrics_format(client):
    """GET /metrics response contains Prometheus-style nv_maser_shim_requests_total line."""
    r = client.get("/metrics")
    assert "nv_maser_shim_requests_total" in r.text


def test_metrics_counts_requests(client):
    """After a valid /shim call, shim_requests_total in /metrics is >= 1.

    The client fixture is module-scoped so counts accumulate — use >= not ==.
    """
    client.post("/shim", json=make_field())
    r = client.get("/metrics")
    assert r.status_code == 200
    for line in r.text.splitlines():
        if line.startswith("nv_maser_shim_requests_total "):
            value = int(line.split()[-1])
            assert value >= 1
            break
    else:
        pytest.fail("nv_maser_shim_requests_total not found in /metrics output")


def test_metrics_report_whether_a_checkpoint_is_loaded(client):
    assert "nv_maser_checkpoint_loaded 1" in client.get("/metrics").text.splitlines()


def test_rate_limiter_fires_429(client):
    """Exhausting the rate limit token bucket returns HTTP 429."""
    from nv_maser.api.server import _rate_limiter
    # Drain the token bucket, then immediately make a request
    with _rate_limiter._lock:
        _rate_limiter._tokens = 0.0
        _rate_limiter._last = time.monotonic()
    try:
        r = client.post("/shim", json=make_field())
        assert r.status_code == 429
    finally:
        # Restore bucket so subsequent tests aren't throttled
        with _rate_limiter._lock:
            _rate_limiter._tokens = float(_rate_limiter._max)


# ---------------------------------------------------------------------------
# /ui tests
# ---------------------------------------------------------------------------

def test_ui_returns_html(client):
    """GET /ui returns HTTP 200 with text/html content-type and NV Maser title."""
    r = client.get("/ui")
    assert r.status_code == 200
    assert "text/html" in r.headers.get("content-type", "")
    assert "NV Maser" in r.text


def test_ui_has_refresh_script(client):
    """GET /ui response contains setInterval (confirms JS auto-refresh is present)."""
    r = client.get("/ui")
    assert r.status_code == 200
    assert "setInterval" in r.text


# ---------------------------------------------------------------------------
# /info tests
# ---------------------------------------------------------------------------

def test_info_endpoint(client):
    """GET /info returns HTTP 200 with expected JSON keys."""
    r = client.get("/info")
    assert r.status_code == 200
    body = r.json()
    for key in ("version", "arch", "grid_size", "num_coils", "onnx_available"):
        assert key in body, f"Missing key: {key}"


def test_info_arch_matches_health(client):
    """GET /info arch field matches GET /health arch field."""
    info = client.get("/info").json()
    health = client.get("/health").json()
    assert info["arch"] == health["arch"]


def test_info_and_openapi_report_the_package_version(client):
    """Both said "1.0.0" while the installed package was 0.1.0."""
    package = installed_version("nv-maser-twin")
    assert client.get("/info").json()["version"] == package
    assert client.get("/openapi.json").json()["info"]["version"] == package


# ---------------------------------------------------------------------------
# /health enriched field tests
# ---------------------------------------------------------------------------

def test_health_has_arch_field(client):
    """GET /health response includes 'arch' key."""
    r = client.get("/health")
    assert r.status_code == 200
    assert "arch" in r.json()


# ---------------------------------------------------------------------------
# /metrics enriched label tests
# ---------------------------------------------------------------------------

def test_metrics_has_arch_label(client):
    """GET /metrics response includes nv_maser_arch label line."""
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "nv_maser_arch" in r.text
