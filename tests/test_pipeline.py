"""End-to-end tests for layout, lint_data, extract, train, eval, and FastAPI server."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from src.backbone import MuQFeatureExtractor, PoolingMode
from src.eval import app as eval_app
from src.eval import evaluate_pool, sweep_thresholds
from src.extract import extract_dataset
from src.layout import parse_track_path
from src.lint_data import check_cross_split_duplicates, check_group_conflicts, check_layout
from src.server import InferenceRuntime, ServerSettings, _load_classifier, app
from src.train import app as train_app
from src.train import hash_feature_split
from tests.test_backbone import DummyMuQ, make_wav_bytes


def _build_synthetic_dataset(root: Path) -> Path:
    """Create a small cleanly separated pos/neg train+eval dataset with synthetic audio."""
    data_dir = root / "data"
    # Pos tracks: high-frequency tones (880-1320 Hz); Neg tracks: low-frequency tones (110-220 Hz)
    specs = [
        ("train", "pos", "artist_a/pos_1.wav", 900.0, 3.0),
        ("train", "pos", "artist_b/pos_2.wav", 1000.0, 3.0),
        ("train", "pos", "pos_flat_3.wav", 1100.0, 7.0),  # multi-chunk full song
        ("train", "pos", "pos_flat_4.wav", 1200.0, 3.0),
        ("train", "neg", "neg_a/neg_1.wav", 110.0, 3.0),
        ("train", "neg", "neg_b/neg_2.wav", 140.0, 3.0),
        ("train", "neg", "neg_flat_3.wav", 170.0, 7.0),
        ("train", "neg", "neg_flat_4.wav", 200.0, 3.0),
        ("eval", "pos", "eval_pos_1.wav", 950.0, 3.0),
        ("eval", "pos", "eval_pos_2.wav", 1150.0, 3.0),
        ("eval", "neg", "eval_neg_1.wav", 120.0, 3.0),
        ("eval", "neg", "eval_neg_2.wav", 180.0, 3.0),
    ]
    for split, label, rel, freq, dur in specs:
        p = data_dir / split / label / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(make_wav_bytes(dur, freq_hz=freq))
    return data_dir


def test_layout_parsing_and_lint(tmp_path: Path) -> None:
    data_dir = _build_synthetic_dataset(tmp_path)
    assert parse_track_path(data_dir / "train/pos/pos_flat_3.wav", data_dir) == (
        "train",
        "pos",
        "pos_flat_3",
        "pos_flat_3",
    )
    assert parse_track_path(data_dir / "train/pos/artist_a/pos_1.wav", data_dir) == (
        "train",
        "pos",
        "artist_a",
        "artist_a/pos_1",
    )

    layout, errors, _warnings = check_layout(data_dir)
    assert not errors
    assert not check_group_conflicts(layout, data_dir)
    assert not check_cross_split_duplicates(layout)


def test_full_pipeline_extract_train_eval_server(tmp_path: Path) -> None:
    data_dir = _build_synthetic_dataset(tmp_path)
    features_path = tmp_path / "artifacts" / "features.npz"
    clf_path = tmp_path / "artifacts" / "clf.joblib"

    extractor = MuQFeatureExtractor(
        model_name="dummy/muq",
        device="cpu",
        use_fp16=False,
        chunk_sec=3.0,
        max_chunks=3,
        layer_start=6,
        layer_end=12,
        pooling=PoolingMode.MEAN_STD,
        _model=DummyMuQ(encoder_dim=32),
    )

    stats = extract_dataset(data_dir, features_path, extractor, batch_size=2, num_workers=2)
    assert stats["tracks_ok"] == 12
    assert stats["tracks_skipped"] == 0
    assert stats["chunks"] > 12  # 7s tracks produced multiple 3s chunks
    assert stats["dim"] == 64

    # Train SVC classifier via Typer CLI with --refit-full
    runner = CliRunner()
    train_res = runner.invoke(
        train_app,
        [
            "--features",
            str(features_path),
            "--output",
            str(clf_path),
            "--refit-full",
            "--val-ratio",
            "0.25",
        ],
    )
    assert train_res.exit_code == 0, train_res.output
    assert clf_path.is_file()
    meta = json.loads(clf_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["backbone"] == "dummy/muq"
    assert meta["pooling"] == "mean_std"
    assert meta["tracks"] == 8

    # Verify non-invasive JSONL training history with deterministic train/eval hashes
    history_path = clf_path.parent / "train_history.jsonl"
    assert history_path.is_file()
    entries = [
        json.loads(line)
        for line in history_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(entries) == 1
    rec = entries[0]
    assert rec["train"]["tracks"] == 8
    assert rec["train"]["pos"] == 4
    assert rec["train"]["neg"] == 4
    assert len(rec["train"]["sha256"]) == 64
    assert rec["eval"]["tracks"] == 4
    assert rec["eval"]["pos"] == 2
    assert rec["eval"]["neg"] == 2
    assert len(rec["eval"]["sha256"]) == 64
    assert "0.85" in rec["eval"]["thresholds"]

    # Order-independence and sensitivity of split hash
    p_a = np.array([r"train\pos\a.wav", r"train\neg\b.wav"])
    p_b = np.array(["train/neg/b.wav", "train/pos/a.wav"])
    y_a = np.array([1, 0])
    y_b = np.array([0, 1])
    x_a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    x_b = np.array([[3.0, 4.0], [1.0, 2.0]], dtype=np.float32)
    assert hash_feature_split(p_a, y_a, x_a) == hash_feature_split(p_b, y_b, x_b)
    assert hash_feature_split(p_a, y_a, x_a) != hash_feature_split(p_a, np.array([0, 0]), x_a)

    # Run src.eval CLI with --sweep and --save-baseline
    baseline_path = tmp_path / "artifacts" / "eval_baseline.json"
    eval_res = runner.invoke(
        eval_app,
        [
            "--features",
            str(features_path),
            "--model",
            str(clf_path),
            "--baseline",
            str(baseline_path),
            "--save-baseline",
            "--sweep",
        ],
    )
    assert eval_res.exit_code == 0, eval_res.output
    assert baseline_path.is_file()

    # Evaluate pool helper
    res = evaluate_pool(np.array([0.9, 0.85, 0.2, 0.1]), np.array([1, 1, 0, 0]))
    assert res["auc"] == 1.0
    rows = sweep_thresholds(np.array([1, 1, 0, 0]), np.array([0.9, 0.85, 0.2, 0.1]), [0.5])
    assert rows[0]["f1"] == 1.0

    # Test FastAPI server (/health, /predict raw bytes, /predict multipart, hot-reload)
    clf, pos_idx = _load_classifier(clf_path)
    settings = ServerSettings(
        model_name="dummy/muq",
        clf_path=clf_path,
        device="cpu",
        use_fp16=False,
        chunk_sec=3.0,
        max_chunks=3,
        layer_start=6,
        layer_end=12,
        pooling="mean_std",
        max_concurrency=2,
        default_threshold=0.5,
        max_audio_bytes=10 * 1024 * 1024,
        log_level="INFO",
    )
    app.state.runtime = InferenceRuntime(
        extractor=extractor,
        classifier=clf,
        pos_class_index=pos_idx,
        clf_mtime_ns=clf_path.stat().st_mtime_ns,
        clf_lock=threading.Lock(),
        semaphore=asyncio.Semaphore(2),
        settings=settings,
    )
    try:
        with TestClient(app) as client:
            h = client.get("/health")
            assert h.status_code == 200
            assert h.json()["model_name"] == "dummy/muq"

            pos_audio = make_wav_bytes(3.0, freq_hz=1050.0)
            neg_audio = make_wav_bytes(3.0, freq_hz=130.0)

            r_pos = client.post(
                "/predict?threshold=0.5",
                content=pos_audio,
                headers={"Content-Type": "audio/wav"},
            )
            assert r_pos.status_code == 200
            p_pos = r_pos.json()
            assert p_pos["chunks"] == 1
            assert 0.0 <= p_pos["score"] <= 1.0

            r_neg = client.post(
                "/predict?threshold=0.5",
                files={"file": ("neg.wav", neg_audio, "audio/wav")},
            )
            assert r_neg.status_code == 200
            p_neg = r_neg.json()
            assert p_pos["margin"] > p_neg["margin"]

            # Touch clf.joblib and verify hot-reload updates mtime
            time.sleep(0.02)
            clf_path.touch()
            r_health2 = client.get("/health")
            assert r_health2.status_code == 200
            assert app.state.runtime.clf_mtime_ns == clf_path.stat().st_mtime_ns

            # Invalid payload returns 400
            r_bad = client.post(
                "/predict", content=b"garbage", headers={"Content-Type": "audio/mpeg"}
            )
            assert r_bad.status_code == 400
    finally:
        app.state.runtime = None
