"""FastAPI persistent inference server for music preference filtering."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import typer
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import UploadFile

try:
    from src.backbone import (
        DEFAULT_CHUNK_SEC,
        DEFAULT_LAYER_END,
        DEFAULT_LAYER_START,
        DEFAULT_MAX_CHUNKS,
        DEFAULT_MODEL_NAME,
        DEFAULT_POOLING,
        MuQFeatureExtractor,
        PoolingMode,
        decode_audio_bytes,
        setup_logging,
    )
except ModuleNotFoundError:
    from backbone import (
        DEFAULT_CHUNK_SEC,
        DEFAULT_LAYER_END,
        DEFAULT_LAYER_START,
        DEFAULT_MAX_CHUNKS,
        DEFAULT_MODEL_NAME,
        DEFAULT_POOLING,
        MuQFeatureExtractor,
        PoolingMode,
        decode_audio_bytes,
        setup_logging,
    )

logger = logging.getLogger(__name__)


class PredictResponse(BaseModel):
    """Inference response returned to crawler clients."""

    model_config = ConfigDict(populate_by_name=True)

    passed: bool = Field(..., alias="pass", description="Whether the track meets the threshold.")
    score: float = Field(..., ge=0.0, le=1.0, description="Predicted positive probability.")
    margin: float = Field(
        ...,
        description="Uncalibrated decision margin; use this (not score) to rank candidates.",
    )
    chunks: int = Field(..., ge=1, description="Number of 30s chunks scored for this audio.")
    duration_sec: float = Field(..., ge=0.0, description="Decoded audio duration in seconds.")


class HealthResponse(BaseModel):
    """Service readiness metadata."""

    status: str
    model_name: str
    device: str
    fp16: bool
    chunk_sec: float
    max_chunks: int
    layer_start: int
    layer_end: int
    pooling: str
    max_concurrency: int
    default_threshold: float
    classifier: str


@dataclass(frozen=True, slots=True)
class ServerSettings:
    """Runtime configuration loaded from environment variables."""

    model_name: str | None
    clf_path: Path
    device: str
    use_fp16: bool
    chunk_sec: float | None
    max_chunks: int | None
    layer_start: int | None
    layer_end: int | None
    pooling: str | None
    max_concurrency: int
    default_threshold: float
    max_audio_bytes: int
    log_level: str

    @classmethod
    def from_env(cls) -> ServerSettings:
        raw_chunk = os.getenv("MD_CHUNK_SEC")
        raw_max_chunks = os.getenv("MD_MAX_CHUNKS")
        raw_lstart = os.getenv("MD_LAYER_START")
        raw_lend = os.getenv("MD_LAYER_END")
        return cls(
            model_name=os.getenv("MD_MODEL_NAME"),
            clf_path=Path(os.getenv("MD_CLF_PATH", "artifacts/clf.joblib")),
            device=os.getenv("MD_DEVICE", "auto"),
            use_fp16=os.getenv("MD_FP16", "true").lower() in {"1", "true", "yes", "on"},
            chunk_sec=float(raw_chunk) if raw_chunk else None,
            max_chunks=int(raw_max_chunks) if raw_max_chunks else None,
            layer_start=int(raw_lstart) if raw_lstart else None,
            layer_end=int(raw_lend) if raw_lend else None,
            pooling=os.getenv("MD_POOLING"),
            max_concurrency=max(1, int(os.getenv("MD_MAX_CONCURRENCY", "2"))),
            default_threshold=float(os.getenv("MD_DEFAULT_THRESHOLD", "0.50")),
            max_audio_bytes=max(1024, int(os.getenv("MD_MAX_AUDIO_BYTES", str(50 * 1024 * 1024)))),
            log_level=os.getenv("MD_LOG_LEVEL", "INFO"),
        )


@dataclass(slots=True)
class InferenceRuntime:
    """Loaded models and concurrency guard held in app.state."""

    extractor: MuQFeatureExtractor
    classifier: Any
    pos_class_index: int
    clf_mtime_ns: int
    clf_lock: threading.Lock
    semaphore: asyncio.Semaphore
    settings: ServerSettings


def _load_classifier(clf_path: Path) -> tuple[Any, int]:
    """Load persisted scikit-learn classifier and resolve the positive class index."""
    if not clf_path.exists():
        raise FileNotFoundError(
            f"Classifier artifact not found at '{clf_path}'. Run src.train first."
        )
    clf: Any = joblib.load(clf_path)
    if not hasattr(clf, "predict_proba") or not hasattr(clf, "classes_"):
        raise TypeError(
            f"Loaded object from '{clf_path}' does not implement predict_proba/classes_."
        )
    pos_matches = np.where(clf.classes_ == 1)[0]
    if len(pos_matches) != 1:
        raise ValueError(f"Classifier classes_ must contain label 1, got {clf.classes_}.")
    return clf, int(pos_matches[0])


def _model_meta_path(clf_path: Path) -> Path:
    return clf_path.with_suffix(".meta.json")


def _read_model_meta(clf_path: Path) -> dict[str, Any]:
    try:
        return json.loads(_model_meta_path(clf_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _resolve_model_config(
    settings: ServerSettings,
) -> tuple[str, float, int, int, int, str]:
    """Follow the extraction config recorded in clf.meta.json unless explicitly overridden."""
    meta = _read_model_meta(settings.clf_path)
    trained_model = str(meta.get("backbone") or DEFAULT_MODEL_NAME)
    trained_chunk = float(meta.get("chunk_sec") or DEFAULT_CHUNK_SEC)
    trained_max_chunks = int(meta.get("max_chunks") or DEFAULT_MAX_CHUNKS)
    trained_lstart = int(meta.get("layer_start") or DEFAULT_LAYER_START)
    trained_lend = int(meta.get("layer_end") or DEFAULT_LAYER_END)
    trained_pooling = str(meta.get("pooling") or DEFAULT_POOLING.value)

    def pick(override: Any, trained: Any, name: str) -> Any:
        if override is not None:
            if meta and override != trained:
                logger.warning(
                    "Override %s=%r does not match trained model (%r); scores may drift.",
                    name,
                    override,
                    trained,
                )
            return override
        return trained

    return (
        pick(settings.model_name, trained_model, "model_name"),
        pick(settings.chunk_sec, trained_chunk, "chunk_sec"),
        pick(settings.max_chunks, trained_max_chunks, "max_chunks"),
        pick(settings.layer_start, trained_lstart, "layer_start"),
        pick(settings.layer_end, trained_lend, "layer_end"),
        pick(settings.pooling, trained_pooling, "pooling"),
    )


def _maybe_reload_classifier(runtime: InferenceRuntime) -> None:
    """Hot-reload clf.joblib when its mtime changes so retraining needs no restart."""
    try:
        mtime = runtime.settings.clf_path.stat().st_mtime_ns
    except OSError:
        return
    if mtime == runtime.clf_mtime_ns:
        return
    with runtime.clf_lock:
        try:
            mtime = runtime.settings.clf_path.stat().st_mtime_ns
        except OSError:
            return
        if mtime == runtime.clf_mtime_ns:
            return
        try:
            classifier, pos_index = _load_classifier(runtime.settings.clf_path)
        except Exception:
            logger.exception("Failed to reload classifier; keeping previous model.")
            return
        runtime.classifier = classifier
        runtime.pos_class_index = pos_index
        runtime.clf_mtime_ns = mtime
        logger.info(
            "Reloaded classifier '%s' (%s).",
            runtime.settings.clf_path,
            type(classifier).__name__,
        )
        meta = _read_model_meta(runtime.settings.clf_path)
        if meta:
            checks = [
                ("backbone", meta.get("backbone"), runtime.extractor.model_name),
                ("pooling", meta.get("pooling"), runtime.extractor.pooling.value),
                ("layer_start", meta.get("layer_start"), runtime.extractor.layer_start),
                ("layer_end", meta.get("layer_end"), runtime.extractor.layer_end),
                ("chunk_sec", meta.get("chunk_sec"), runtime.extractor.chunk_sec),
            ]
            for name, expected, actual in checks:
                if expected is not None and expected != actual:
                    logger.warning(
                        "Retrained model expects %s=%r but server runs %r; restart server.",
                        name,
                        expected,
                        actual,
                    )


def _run_inference_sync(
    runtime: InferenceRuntime, audio_bytes: bytes
) -> tuple[float, float, int, float]:
    """Decode audio bytes, extract MuQ chunk embeddings, and score with classifier."""
    _maybe_reload_classifier(runtime)
    waveform = decode_audio_bytes(audio_bytes, target_sr=runtime.extractor.sample_rate)
    duration_sec = float(len(waveform) / runtime.extractor.sample_rate)
    embeddings = runtime.extractor.extract_waveform(waveform, batch_size=4)

    classifier = runtime.classifier
    pos_index = runtime.pos_class_index
    probs = classifier.predict_proba(embeddings)[:, pos_index]
    score = float(np.mean(probs))
    if hasattr(classifier, "decision_function"):
        margins = np.ravel(classifier.decision_function(embeddings))
        margin = float(np.mean(margins))
    else:
        margin = score
    return score, margin, int(len(embeddings)), duration_sec


async def _extract_audio_bytes(request: Request, max_audio_bytes: int) -> bytes:
    """Read audio bytes from multipart/form-data upload or raw request body."""
    content_type = request.headers.get("content-type", "").lower()

    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        upload: UploadFile | None = None
        candidate = form.get("file")
        if isinstance(candidate, UploadFile):
            upload = candidate
        else:
            for value in form.values():
                if isinstance(value, UploadFile):
                    upload = value
                    break
        if upload is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Multipart request must include an uploaded file field (e.g. 'file').",
            )
        data = await upload.read(max_audio_bytes + 1)
        await upload.close()
    else:
        data = await request.body()

    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request contains no audio data.",
        )
    if len(data) > max_audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Audio payload exceeds limit of {max_audio_bytes} bytes.",
        )
    return data


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load MuQ backbone and clf.joblib on startup and release resources on shutdown."""
    if getattr(app.state, "runtime", None) is not None:
        yield
        return

    settings = ServerSettings.from_env()
    setup_logging(settings.log_level)

    logger.info("Initializing inference runtime (max_concurrency=%d)...", settings.max_concurrency)
    model_name, chunk_sec, max_chunks, layer_start, layer_end, pooling = _resolve_model_config(
        settings
    )
    extractor = MuQFeatureExtractor(
        model_name=model_name,
        device=settings.device,
        use_fp16=settings.use_fp16,
        chunk_sec=chunk_sec,
        max_chunks=max_chunks,
        layer_start=layer_start,
        layer_end=layer_end,
        pooling=pooling,
    )
    classifier, pos_class_index = _load_classifier(settings.clf_path)
    clf_mtime_ns = settings.clf_path.stat().st_mtime_ns

    app.state.runtime = InferenceRuntime(
        extractor=extractor,
        classifier=classifier,
        pos_class_index=pos_class_index,
        clf_mtime_ns=clf_mtime_ns,
        clf_lock=threading.Lock(),
        semaphore=asyncio.Semaphore(settings.max_concurrency),
        settings=settings,
    )
    logger.info(
        "Inference service ready | clf='%s' | device=%s | fp16=%s | layers=%d..%d | pooling=%s | "
        "default_threshold=%.2f",
        settings.clf_path,
        extractor.device,
        extractor.use_fp16,
        extractor.layer_start,
        extractor.layer_end,
        extractor.pooling.value,
        settings.default_threshold,
    )

    try:
        yield
    finally:
        logger.info("Shutting down inference runtime and releasing resources...")
        app.state.runtime = None
        del extractor
        del classifier
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


app = FastAPI(
    title="Music Detective - Audio Feature Filter API",
    version="0.1.0",
    lifespan=lifespan,
)


def _get_runtime(request: Request) -> InferenceRuntime:
    runtime: InferenceRuntime | None = getattr(request.app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference runtime is not initialized.",
        )
    return runtime


@app.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Return service health and active runtime configuration."""
    runtime = _get_runtime(request)
    _maybe_reload_classifier(runtime)
    return HealthResponse(
        status="ok",
        model_name=runtime.extractor.model_name,
        device=str(runtime.extractor.device),
        fp16=runtime.extractor.use_fp16,
        chunk_sec=runtime.extractor.chunk_sec,
        max_chunks=runtime.extractor.max_chunks,
        layer_start=runtime.extractor.layer_start,
        layer_end=runtime.extractor.layer_end,
        pooling=runtime.extractor.pooling.value,
        max_concurrency=runtime.settings.max_concurrency,
        default_threshold=runtime.settings.default_threshold,
        classifier=type(runtime.classifier).__name__,
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    response_model_by_alias=True,
)
async def predict(
    request: Request,
    threshold: float | None = Query(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional decision threshold in [0, 1]. Defaults to server setting.",
    ),
) -> PredictResponse:
    """Score an uploaded audio file or raw audio byte stream (30s preview or full track)."""
    runtime = _get_runtime(request)
    effective_threshold = runtime.settings.default_threshold if threshold is None else threshold

    audio_bytes = await _extract_audio_bytes(request, runtime.settings.max_audio_bytes)

    async with runtime.semaphore:
        try:
            score, margin, chunks, duration_sec = await asyncio.to_thread(
                _run_inference_sync, runtime, audio_bytes
            )
        except ValueError as exc:
            logger.warning("Rejected invalid audio payload: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except torch.cuda.OutOfMemoryError as exc:
            logger.exception("CUDA OOM during inference.")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="GPU memory temporarily exhausted; retry later.",
            ) from exc
        except Exception as exc:
            logger.exception("Unhandled inference error.")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Internal inference error.",
            ) from exc

    passed = score >= effective_threshold
    return PredictResponse(
        passed=passed,
        score=round(score, 6),
        margin=round(margin, 6),
        chunks=chunks,
        duration_sec=round(duration_sec, 2),
    )


cli = typer.Typer(help="Launch the FastAPI music preference inference server.")


@cli.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host address."),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port."),
    clf_path: Path = typer.Option(
        Path("artifacts/clf.joblib"),
        "--clf-path",
        help="Path to the trained classifier artifact.",
    ),
    model_name: str | None = typer.Option(
        None, "--model-name", help="Override HuggingFace MuQ model ID."
    ),
    device: str = typer.Option(
        "auto", "--device", help="Torch device ('auto', 'cuda', 'mps', or 'cpu')."
    ),
    fp16: bool = typer.Option(
        True, "--fp16/--no-fp16", help="Use CUDA FP16 autocast during inference."
    ),
    chunk_sec: float | None = typer.Option(None, "--chunk-sec", help="Override chunk length (s)."),
    max_chunks: int | None = typer.Option(None, "--max-chunks", help="Override max chunks/track."),
    layer_start: int | None = typer.Option(None, "--layer-start", help="Override start layer."),
    layer_end: int | None = typer.Option(None, "--layer-end", help="Override end layer."),
    pooling: PoolingMode | None = typer.Option(
        None, "--pooling", case_sensitive=False, help="Override pooling mode."
    ),
    max_concurrency: int = typer.Option(
        2,
        "--max-concurrency",
        min=1,
        max=8,
        help="Maximum concurrent GPU inferences (2 is safe for 8GB VRAM).",
    ),
    default_threshold: float = typer.Option(
        0.50,
        "--default-threshold",
        min=0.0,
        max=1.0,
        help="Default classification threshold when not passed in query string.",
    ),
    log_level: str = typer.Option("INFO", "--log-level", help="Logging verbosity."),
) -> None:
    """Start uvicorn with a single worker so GPU models stay resident in VRAM."""
    os.environ["MD_CLF_PATH"] = str(clf_path)
    if model_name is not None:
        os.environ["MD_MODEL_NAME"] = model_name
    os.environ["MD_DEVICE"] = device
    os.environ["MD_FP16"] = "true" if fp16 else "false"
    if chunk_sec is not None:
        os.environ["MD_CHUNK_SEC"] = str(chunk_sec)
    if max_chunks is not None:
        os.environ["MD_MAX_CHUNKS"] = str(max_chunks)
    if layer_start is not None:
        os.environ["MD_LAYER_START"] = str(layer_start)
    if layer_end is not None:
        os.environ["MD_LAYER_END"] = str(layer_end)
    if pooling is not None:
        os.environ["MD_POOLING"] = pooling.value
    os.environ["MD_MAX_CONCURRENCY"] = str(max_concurrency)
    os.environ["MD_DEFAULT_THRESHOLD"] = str(default_threshold)
    os.environ["MD_LOG_LEVEL"] = log_level

    uvicorn.run(
        app,
        host=host,
        port=port,
        workers=1,
        log_level=log_level.lower(),
    )


if __name__ == "__main__":
    cli()
