"""FastAPI inference server for real-time field shimming.

Startup settings come from the same layered configuration as the command
line (see :mod:`nv_maser.config_loader`) plus three server variables:

``NV_MASER_CHECKPOINT``
    Checkpoint to serve. Default: ``<training.checkpoint_dir>/best.pt``.
``NV_MASER_ALLOW_UNTRAINED``
    ``1`` lets ``/shim`` answer from a randomly initialised network when no
    checkpoint is loaded. Off by default: such currents are meaningless.
``NV_MASER_FIELD_TOLERANCE``
    Largest accepted ``|B - B0|`` as a fraction of B0. Default: derived from
    the configured disturbance model (see :func:`default_field_tolerance`).

``python -m nv_maser serve`` passes its own resolved settings through
:func:`configure` instead, so ``--config``, ``--arch`` and ``--checkpoint``
apply to the server too.
"""
import asyncio
import json as _json
import logging
import os as _os
import secrets
import threading
import time
from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, StrictFloat
from starlette.requests import Request
from starlette.responses import HTMLResponse, PlainTextResponse

from .. import __version__
from ..config import SimConfig
from ..config_loader import ConfigError, LoadedConfig, load_config
from ..physics.environment import FieldEnvironment
from .checkpoint import (
    CheckpointError,
    build_controller_for,
    config_for_checkpoint,
    read_checkpoint,
)

ENV_CHECKPOINT = "NV_MASER_CHECKPOINT"
ENV_ALLOW_UNTRAINED = "NV_MASER_ALLOW_UNTRAINED"
ENV_FIELD_TOLERANCE = "NV_MASER_FIELD_TOLERANCE"


class _JsonFormatter(logging.Formatter):
    """Emit each log record as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return _json.dumps(payload)


def _configure_logging() -> None:
    """Configure root logging. JSON format when LOG_FORMAT=json env var is set."""
    fmt = _os.environ.get("LOG_FORMAT", "text").lower()
    handler = logging.StreamHandler()
    if fmt == "json":
        handler.setFormatter(_JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s — %(message)s")
        )
    root = logging.getLogger()
    if not root.handlers:
        root.addHandler(handler)
    root.setLevel(logging.INFO)


_configure_logging()

logger = logging.getLogger("nv_maser.api")


class _Metrics:
    """Thread-safe request counters and latency accumulator."""

    def __init__(self):
        self._lock = threading.Lock()
        self.shim_requests_total: int = 0
        self.shim_errors_total: int = 0
        self.shim_latency_ms_sum: float = 0.0
        self.shim_latency_ms_count: int = 0

    def record_shim(self, latency_ms: float, error: bool = False) -> None:
        with self._lock:
            self.shim_requests_total += 1
            if error:
                self.shim_errors_total += 1
            else:
                self.shim_latency_ms_sum += latency_ms
                self.shim_latency_ms_count += 1

    def avg_latency_ms(self) -> float:
        with self._lock:
            if self.shim_latency_ms_count == 0:
                return 0.0
            return self.shim_latency_ms_sum / self.shim_latency_ms_count


_metrics = _Metrics()
_start_time = time.time()


# ── Startup settings ────────────────────────────────────────────


def _env_flag(environ: Mapping[str, str], name: str) -> bool:
    raw = environ.get(name, "").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    raise ConfigError(f"{name} must be 1 or 0, not {environ.get(name)!r}")


def default_field_tolerance(config: SimConfig) -> float:
    """Largest plausible ``|B - B0| / B0`` for a field sent to ``/shim``.

    The larger of 20 % and 1.1 times the biggest excursion the configured
    disturbance model can produce (every mode at full amplitude and in
    phase, plus the optional interference terms). With the built-in defaults
    that is 55 % of B0: wide enough for every field the controller was
    trained on, narrow enough to reject a map sent in millitesla, microtesla
    or gauss, a deviation map centred on zero, and an all-zero field.
    """
    disturbance = config.disturbance
    envelope = disturbance.num_modes * disturbance.max_amplitude_tesla
    if disturbance.mains_hum_enabled:
        envelope += disturbance.mains_hum_amplitude_tesla
    if disturbance.transient_enabled:
        envelope += disturbance.transient_amplitude_tesla
    return max(0.2, 1.1 * envelope / abs(config.field.b0_tesla))


@dataclass(frozen=True)
class ServerSettings:
    """Everything the server needs to start, resolved before startup."""

    loaded: LoadedConfig
    checkpoint_path: Path
    checkpoint_required: bool = False
    """True when the operator named the checkpoint: it must then exist."""
    allow_untrained: bool = False
    field_tolerance: float | None = None
    """Fraction of B0; ``None`` uses :func:`default_field_tolerance`."""

    @classmethod
    def resolve(
        cls,
        *,
        loaded: LoadedConfig | None = None,
        checkpoint_path: str | _os.PathLike[str] | None = None,
        allow_untrained: bool | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> "ServerSettings":
        """Fill every setting that was not given from the environment."""
        environ = _os.environ if environ is None else environ
        if loaded is None:
            loaded = load_config(environ=environ)
        if checkpoint_path is None:
            checkpoint_path = environ.get(ENV_CHECKPOINT) or None
        required = checkpoint_path is not None
        if checkpoint_path is None:
            checkpoint_path = Path(loaded.config.training.checkpoint_dir) / "best.pt"
        if allow_untrained is None:
            allow_untrained = _env_flag(environ, ENV_ALLOW_UNTRAINED)
        tolerance: float | None = None
        raw_tolerance = environ.get(ENV_FIELD_TOLERANCE, "").strip()
        if raw_tolerance:
            try:
                tolerance = float(raw_tolerance)
            except ValueError:
                tolerance = float("nan")
            if not (tolerance > 0 and np.isfinite(tolerance)):
                raise ConfigError(
                    f"{ENV_FIELD_TOLERANCE} must be a positive fraction of B0 "
                    f"such as 0.2, not {raw_tolerance!r}"
                )
        return cls(
            loaded=loaded,
            checkpoint_path=Path(checkpoint_path),
            checkpoint_required=required,
            allow_untrained=allow_untrained,
            field_tolerance=tolerance,
        )


@dataclass(frozen=True)
class _ServerState:
    """One consistent set of config, physics and controller.

    Replaced as a whole on ``/reload`` so that ``/shim`` never sees a new
    controller next to an old grid.
    """

    settings: ServerSettings
    config: SimConfig
    env: FieldEnvironment
    model: torch.nn.Module
    checkpoint_sha256: str | None
    field_limit_tesla: float

    @property
    def checkpoint_loaded(self) -> bool:
        return self.checkpoint_sha256 is not None

    @property
    def ready(self) -> bool:
        """True when ``/shim`` may answer."""
        return self.checkpoint_loaded or self.settings.allow_untrained

    @property
    def status(self) -> str:
        if self.checkpoint_loaded:
            return "ok"
        return "untrained" if self.settings.allow_untrained else "no_checkpoint"

    @property
    def arch(self) -> str:
        return self.config.model.architecture.value


_state: _ServerState | None = None
_pending_settings: ServerSettings | None = None
_pending_state: _ServerState | None = None


def configure(
    settings: ServerSettings | None, *, prebuilt: _ServerState | None = None
) -> None:
    """Set what the next startup uses; ``None`` goes back to the environment.

    *prebuilt* is a state already built from *settings* with
    :func:`build_state`, so a caller that checked the settings before starting
    the server does not load the checkpoint twice.
    """
    global _pending_settings, _pending_state
    _pending_settings = settings
    _pending_state = prebuilt if settings is not None else None


def build_state(
    settings: ServerSettings, previous: _ServerState | None = None
) -> _ServerState:
    """Load the checkpoint and build the controller and physics for *settings*.

    Raises :class:`CheckpointError` when a checkpoint that was asked for is
    missing, unreadable, or contradicts an explicit setting.
    """
    config = settings.loaded.config
    path = settings.checkpoint_path
    checkpoint = None
    if path.is_file():
        checkpoint = read_checkpoint(path)
        config = config_for_checkpoint(config, checkpoint, settings.loaded.is_explicit)
    elif settings.checkpoint_required:
        raise CheckpointError(f"checkpoint not found: {path}")
    model = build_controller_for(config, checkpoint)
    if previous is not None and previous.config == config:
        env = previous.env
    else:
        env = FieldEnvironment(config)
    tolerance = settings.field_tolerance
    if tolerance is None:
        tolerance = default_field_tolerance(config)
    return _ServerState(
        settings=settings,
        config=config,
        env=env,
        model=model,
        checkpoint_sha256=checkpoint.sha256 if checkpoint is not None else None,
        field_limit_tesla=tolerance * abs(config.field.b0_tesla),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _state
    settings = _pending_settings or ServerSettings.resolve()
    state = _pending_state or build_state(settings)
    _state = state
    logger.info(
        "NV Maser API %s ready | grid=%dx%d | coils=%d | arch=%s | checkpoint=%s",
        __version__,
        state.config.grid.size,
        state.config.grid.size,
        state.config.coils.num_coils,
        state.arch,
        f"{settings.checkpoint_path} sha256={state.checkpoint_sha256}"
        if state.checkpoint_loaded
        else "none",
    )
    if not state.checkpoint_loaded:
        if settings.allow_untrained:
            logger.warning(
                "No checkpoint at %s; %s=1, so /shim answers from RANDOM weights. "
                "Never drive real coils from this server.",
                settings.checkpoint_path,
                ENV_ALLOW_UNTRAINED,
            )
        else:
            logger.warning(
                "No checkpoint at %s: /shim returns 503 until one is trained "
                "and loaded with POST /reload.",
                settings.checkpoint_path,
            )
    if not _API_KEY:
        logger.warning("NV_MASER_API_KEY not set — authentication disabled")
    try:
        yield
    finally:
        _state = None


app = FastAPI(title="NV Maser Shim API", version=__version__, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost", "http://localhost:8000", "http://127.0.0.1:8000"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)

# ── API key authentication ──────────────────────────────────────
_raw_api_key = _os.environ.get("NV_MASER_API_KEY")
if _raw_api_key == "":
    raise RuntimeError(
        "NV_MASER_API_KEY is set but empty. "
        "Provide a non-empty key to require authentication, or unset it to disable auth."
    )
_API_KEY: str | None = _raw_api_key  # None → auth disabled; non-empty str → required
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _keys_match(supplied: str, expected: str) -> bool:
    """Constant-time comparison that accepts any header value.

    ``secrets.compare_digest`` raises TypeError for a non-ASCII ``str``, which
    turned a wrong key containing such a character into a 500. Bytes compare
    without that restriction. Starlette decodes header bytes as latin-1, so
    encoding the same way gives back what the client sent; a client sends a
    non-ASCII key as UTF-8.
    """
    try:
        supplied_bytes = supplied.encode("latin-1")
    except UnicodeEncodeError:
        supplied_bytes = supplied.encode("utf-8")
    return secrets.compare_digest(supplied_bytes, expected.encode("utf-8"))


async def _verify_api_key(api_key: str | None = Security(_api_key_header)) -> str | None:
    """Verify API key when NV_MASER_API_KEY is set; skip when unset."""
    if _API_KEY is None:
        return None  # Auth disabled — NV_MASER_API_KEY not set
    if not api_key or not _keys_match(api_key, _API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return api_key


# ── Rate limiter (simple token bucket) ──────────────────────────
class _RateLimiter:
    def __init__(self, max_rpm: int = 300):
        self._lock = threading.Lock()
        self._max = max_rpm
        self._tokens = float(max_rpm)
        self._last = time.monotonic()

    def allow(self) -> bool:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last
            self._tokens = min(self._max, self._tokens + elapsed * self._max / 60.0)
            self._last = now
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return True
            return False


_rate_limiter = _RateLimiter(
    max_rpm=int(_os.environ.get("NV_MASER_RATE_LIMIT_RPM", "300"))
)

MAX_BODY_BYTES = 1 * 1024 * 1024  # 1 MB


@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_BODY_BYTES:
                return JSONResponse(status_code=413, content={"detail": "Request body too large"})
        except (ValueError, OverflowError):
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length"})
    elif request.method in ("POST", "PUT", "PATCH"):
        # Chunked transfer-encoding omits Content-Length; read body to enforce limit.
        # request.body() caches the result so downstream handlers can still read it.
        body = await request.body()
        if len(body) > MAX_BODY_BYTES:
            return JSONResponse(status_code=413, content={"detail": "Request body too large"})
    return await call_next(request)


# The interactive API pages load Swagger UI and ReDoc from a CDN, which the
# strict policy would block. They get their own policy; every other response
# keeps the strict one.
CSP_DEFAULT = (
    "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'"
)
CSP_API_DOCS = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; "
    "img-src 'self' data: https://fastapi.tiangolo.com https://cdn.redoc.ly; "
    "worker-src 'self' blob:"
)
API_DOCS_PATHS = frozenset({"/docs", "/redoc", "/docs/oauth2-redirect"})


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = (
        CSP_API_DOCS if request.url.path in API_DOCS_PATHS else CSP_DEFAULT
    )
    return response


@app.exception_handler(Exception)
async def _global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


class FieldRequest(BaseModel):
    distorted_field: list[list[StrictFloat]] = Field(
        ...,
        description=(
            "The measured field map: grid_size rows of grid_size numbers, each "
            "the absolute field in tesla (not a deviation from B0, and not "
            "millitesla, microtesla or gauss). Numbers only: strings and "
            "booleans are rejected."
        ),
    )


def _compute_physics_metrics(env: FieldEnvironment, corrected_field: np.ndarray) -> dict:
    """Compute physics metrics for the corrected field."""
    phys = env.compute_uniformity_metric(corrected_field)
    return {
        "cooperativity": phys.cooperativity,
        "gain_budget": phys.gain_budget,
        "masing": phys.cooperativity > 1.0,
    }


class ShimResponse(BaseModel):
    currents: list[float]
    corrected_field_variance: float
    distorted_field_variance: float
    improvement_factor: float | None = Field(
        None,
        description=(
            "Variance before / variance after. Null when the corrected "
            "variance is below what the float32 controller input can resolve."
        ),
    )
    inference_ms: float
    # Physics metrics
    snr_db: float | None = None  # always null: the report has no signal chain
    cooperativity: float | None = None
    gain_budget: float | None = None
    masing: bool | None = None


class HealthResponse(BaseModel):
    status: str = Field(
        description="'ok' (trained checkpoint loaded), 'untrained' (random "
        "weights, allowed explicitly) or 'no_checkpoint' (/shim refuses)."
    )
    model_loaded: bool = Field(description="True when /shim will answer.")
    checkpoint_loaded: bool = Field(
        description="True when the weights come from a checkpoint file."
    )
    checkpoint_sha256: str | None = Field(
        description="SHA-256 of the loaded checkpoint file, else null."
    )
    grid_size: int
    arch: str
    coils: int
    uptime_s: float


@app.get("/health", response_model=HealthResponse)
async def health():
    state = _state
    return HealthResponse(
        status=state.status if state else "starting",
        model_loaded=state.ready if state else False,
        checkpoint_loaded=state.checkpoint_loaded if state else False,
        checkpoint_sha256=state.checkpoint_sha256 if state else None,
        grid_size=state.config.grid.size if state else 0,
        arch=state.arch if state else "unknown",
        coils=state.config.coils.num_coils if state else 0,
        uptime_s=round(time.time() - _start_time, 2),
    )


def _float32_variance_floor(b0_tesla: float) -> float:
    """Variance below which a float32 field map carries no information.

    The controller reads the map as float32, whose spacing near B0 is about
    ``B0 * eps``. For 50 mT that is 6 nT, a variance of about 3.6e-17 T².
    """
    return float((abs(b0_tesla) * np.finfo(np.float32).eps) ** 2)


def _validated_field(rows: list[list[float]], state: _ServerState) -> np.ndarray:
    """The request field as float64, or a 422 that says what is wrong."""
    size = state.config.grid.size
    if len(rows) != size:
        raise HTTPException(status_code=422, detail=f"Field must be {size}\u00d7{size}")
    if any(len(row) != size for row in rows):
        raise HTTPException(status_code=422, detail=f"All rows must have {size} columns")
    field = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(field).all():
        raise HTTPException(status_code=422, detail="Field contains NaN or Inf values")

    b0 = state.config.field.b0_tesla
    limit = state.field_limit_tesla
    outside = int(np.count_nonzero(np.abs(field - b0) > limit))
    if outside:
        # np.min(field), not field.min(): the type stubs of numpy 2.5 no longer
        # accept the method without arguments, and mypy fails on it.
        lowest, highest = float(np.min(field)), float(np.max(field))
        raise HTTPException(
            status_code=422,
            detail=(
                "distorted_field must be the absolute field in tesla, within "
                f"\u00b1{limit * 1e3:.4g} mT of B0 = {b0 * 1e3:.4g} mT. "
                f"{outside} of {field.size} values are outside that range "
                f"(received {lowest:.4g} T to {highest:.4g} T). "
                "Check the unit (tesla, not mT, \u00b5T or gauss) and that this "
                "is the full field, not a deviation map."
            ),
        )
    return field


@app.post("/shim", response_model=ShimResponse)
async def shim(req: FieldRequest, _key: str | None = Security(_verify_api_key)):
    if not _rate_limiter.allow():
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    state = _state
    if state is None:
        _metrics.record_shim(0.0, error=True)
        raise HTTPException(status_code=503, detail="Server not initialised")
    if not state.ready:
        _metrics.record_shim(0.0, error=True)
        raise HTTPException(
            status_code=503,
            detail=(
                "No trained checkpoint is loaded, so there are no meaningful "
                "currents to return. Train one and POST /reload, or set "
                f"{ENV_ALLOW_UNTRAINED}=1 to accept random weights for testing."
            ),
        )

    try:
        field = _validated_field(req.distorted_field, state)
    except HTTPException:
        _metrics.record_shim(0.0, error=True)
        raise

    x = torch.from_numpy(field.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    t0 = time.perf_counter()
    with torch.no_grad():
        currents = state.model(x).squeeze(0).numpy()
    inference_ms = (time.perf_counter() - t0) * 1000

    # Statistics in float64: float32 cannot resolve sub-microtesla residuals
    # on a 50 mT field.
    coil_field = np.asarray(state.env.coils.compute_field(currents), dtype=np.float64)
    corrected = field + coil_field
    mask = state.env.grid.active_zone_mask
    distorted_variance = float(np.var(field[mask]))
    corrected_variance = float(np.var(corrected[mask]))
    improvement: float | None = None
    if corrected_variance >= _float32_variance_floor(state.config.field.b0_tesla):
        improvement = distorted_variance / corrected_variance

    # Run physics metrics in a thread pool — ODE solvers may block O(ms–100ms)
    loop = asyncio.get_running_loop()
    phys_metrics = await loop.run_in_executor(
        None, _compute_physics_metrics, state.env, corrected
    )

    # Record success only after all computation completes
    _metrics.record_shim(inference_ms)

    return ShimResponse(
        currents=currents.tolist(),
        corrected_field_variance=corrected_variance,
        distorted_field_variance=distorted_variance,
        improvement_factor=improvement,
        inference_ms=inference_ms,
        **phys_metrics,
    )


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics() -> str:
    """Prometheus-compatible plain-text metrics."""
    state = _state
    avg_lat = _metrics.avg_latency_ms()
    lines = [
        "# HELP nv_maser_shim_requests_total Total /shim requests",
        "# TYPE nv_maser_shim_requests_total counter",
        f"nv_maser_shim_requests_total {_metrics.shim_requests_total}",
        "# HELP nv_maser_shim_errors_total Total /shim errors (503+422)",
        "# TYPE nv_maser_shim_errors_total counter",
        f"nv_maser_shim_errors_total {_metrics.shim_errors_total}",
        "# HELP nv_maser_shim_latency_ms_avg Average /shim inference latency (ms)",
        "# TYPE nv_maser_shim_latency_ms_avg gauge",
        f"nv_maser_shim_latency_ms_avg {avg_lat:.4f}",
        "# HELP nv_maser_arch Architecture in use",
        "# TYPE nv_maser_arch gauge",
        f'nv_maser_arch{{arch="{state.arch if state else "unknown"}"}} 1',
        "# HELP nv_maser_coils Number of shimming coils",
        "# TYPE nv_maser_coils gauge",
        f"nv_maser_coils {state.config.coils.num_coils if state else 0}",
        "# HELP nv_maser_checkpoint_loaded 1 when trained weights are loaded",
        "# TYPE nv_maser_checkpoint_loaded gauge",
        f"nv_maser_checkpoint_loaded {int(bool(state and state.checkpoint_loaded))}",
    ]
    return "\n".join(lines) + "\n"


class ReloadResponse(BaseModel):
    status: str
    checkpoint: str
    checkpoint_sha256: str
    arch: str


_DASHBOARD_HTML = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>NV Maser Status</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    body { font-family: monospace; background: #0d1117; color: #e6edf3; margin: 0; padding: 24px; }
    h1 { color: #58a6ff; margin-bottom: 4px; }
    .subtitle { color: #8b949e; font-size: 12px; margin-bottom: 24px; }
    .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; margin: 12px 0; }
    .badge { display: inline-block; padding: 3px 10px; border-radius: 12px; font-size: 12px; font-weight: bold; }
    .ok { background: #238636; color: #fff; }
    .err { background: #da3633; color: #fff; }
    .label { color: #8b949e; font-size: 12px; }
    .val { font-size: 22px; font-weight: bold; color: #e6edf3; }
    .row { display: flex; gap: 24px; flex-wrap: wrap; }
    .metric { min-width: 140px; }
    .bar-bg { background: #21262d; border-radius: 4px; height: 8px; margin-top: 8px; }
    .bar-fill { background: #238636; height: 8px; border-radius: 4px; transition: width 0.3s; }
    .ts { color: #8b949e; font-size: 11px; text-align: right; margin-top: 8px; }
  </style>
</head>
<body>
  <h1>NV Maser Digital Twin</h1>
  <div class="subtitle">Real-time inference server status</div>

  <div class="card">
    <div class="row" style="align-items:center;justify-content:space-between">
      <div>Status: <span id="status-badge" class="badge ok">OK</span></div>
      <div class="ts" id="last-update">Connecting...</div>
    </div>
  </div>

  <div class="card">
    <div class="label" style="margin-bottom:10px">Model Info</div>
    <div class="row">
      <div class="metric"><div class="label">Architecture</div><div class="val" id="arch">-</div></div>
      <div class="metric"><div class="label">Grid Size</div><div class="val" id="grid">-</div></div>
      <div class="metric"><div class="label">Coils</div><div class="val" id="coils">-</div></div>
      <div class="metric"><div class="label">Uptime</div><div class="val" id="uptime">-</div></div>
    </div>
  </div>

  <div class="card">
    <div class="label" style="margin-bottom:10px">Shim Requests</div>
    <div class="row">
      <div class="metric"><div class="label">Total</div><div class="val" id="req-total">-</div></div>
      <div class="metric"><div class="label">Errors</div><div class="val" id="req-errors">-</div></div>
      <div class="metric"><div class="label">Avg Latency</div><div class="val" id="req-latency">-</div></div>
    </div>
    <div class="label" style="margin-top:12px">Success Rate</div>
    <div class="bar-bg"><div class="bar-fill" id="success-bar" style="width:100%"></div></div>
  </div>

  <script>
    function parseProm(text) {
      const out = {};
      text.split('\\n').forEach(line => {
        if (line.startsWith('#') || !line.trim()) return;
        const m = line.match(/^(\\S+?)(?:\\{[^}]*\\})?\\s+([\\d.]+)/);
        if (m) out[m[1]] = parseFloat(m[2]);
        const lm = line.match(/^\\S+\\{arch="([^"]+)"\\}/);
        if (lm) out['_arch'] = lm[1];
      });
      return out;
    }
    async function refresh() {
      try {
        const [h, m] = await Promise.all([
          fetch('/health').then(r => r.json()),
          fetch('/metrics').then(r => r.text())
        ]);
        const p = parseProm(m);
        document.getElementById('status-badge').textContent = h.status.toUpperCase();
        document.getElementById('status-badge').className = 'badge ' + (h.status === 'ok' ? 'ok' : 'err');
        document.getElementById('arch').textContent = h.arch || p['_arch'] || '-';
        document.getElementById('grid').textContent = h.grid_size ? h.grid_size + 'x' + h.grid_size : '-';
        document.getElementById('coils').textContent = h.coils ?? '-';
        document.getElementById('uptime').textContent = h.uptime_s != null ? h.uptime_s + 's' : '-';
        const total = p['nv_maser_shim_requests_total'] ?? 0;
        const errors = p['nv_maser_shim_errors_total'] ?? 0;
        const lat = p['nv_maser_shim_latency_ms_avg'] ?? 0;
        document.getElementById('req-total').textContent = total;
        document.getElementById('req-errors').textContent = errors;
        document.getElementById('req-latency').textContent = lat.toFixed(3) + ' ms';
        const pct = total > 0 ? Math.round(((total - errors) / total) * 100) : 100;
        document.getElementById('success-bar').style.width = pct + '%';
        document.getElementById('last-update').textContent = 'Updated: ' + new Date().toLocaleTimeString();
      } catch(e) {
        document.getElementById('status-badge').textContent = 'UNREACHABLE';
        document.getElementById('status-badge').className = 'badge err';
      }
    }
    refresh();
    setInterval(refresh, 5000);
  </script>
</body>
</html>"""


@app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
async def dashboard():
    """Minimal HTML status dashboard (auto-refreshes every 5 s)."""
    return HTMLResponse(content=_DASHBOARD_HTML)


class InfoResponse(BaseModel):
    version: str
    arch: str
    grid_size: int
    num_coils: int
    onnx_available: bool


@app.get("/info", response_model=InfoResponse)
async def info():
    """Static model/server info."""
    try:
        import onnxruntime  # noqa: F401
        onnx_ok = True
    except ImportError:
        onnx_ok = False
    state = _state
    return InfoResponse(
        version=__version__,
        arch=state.arch if state else "unknown",
        grid_size=state.config.grid.size if state else 0,
        num_coils=state.config.coils.num_coils if state else 0,
        onnx_available=onnx_ok,
    )


@app.post("/reload", response_model=ReloadResponse)
async def reload_model(_key: str | None = Security(_verify_api_key)):
    """Reload the model checkpoint from disk (hot-reload without server restart)."""
    global _state
    state = _state
    if state is None:
        raise HTTPException(status_code=503, detail="Server not initialised")
    path = state.settings.checkpoint_path
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"No checkpoint found at {path}")
    # Build the new state completely before swapping the global reference, so
    # /shim always reads one consistent state (old or new). A checkpoint that
    # cannot be served leaves the running state untouched.
    try:
        new_state = build_state(state.settings, previous=state)
    except CheckpointError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    # Atomic reference swap — CPython GIL makes single assignment atomic
    _state = new_state
    logger.info(
        "Model reloaded from checkpoint: %s sha256=%s", path, new_state.checkpoint_sha256
    )
    return ReloadResponse(
        status="reloaded",
        checkpoint=str(path),
        checkpoint_sha256=new_state.checkpoint_sha256 or "",
        arch=new_state.arch,
    )
