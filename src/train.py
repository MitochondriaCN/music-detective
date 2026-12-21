"""Train and evaluate a binary classifier on cached MuQ audio features."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import typer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.svm import SVC

try:
    from src.backbone import (
        DEFAULT_CHUNK_SEC,
        DEFAULT_LAYER_END,
        DEFAULT_LAYER_START,
        DEFAULT_MAX_CHUNKS,
        DEFAULT_MODEL_NAME,
        DEFAULT_POOLING,
        SAMPLE_RATE,
        setup_logging,
    )
    from src.layout import group_ids_from_paths, splits_from_paths, track_ids_from_paths
except ModuleNotFoundError:
    from backbone import (
        DEFAULT_CHUNK_SEC,
        DEFAULT_LAYER_END,
        DEFAULT_LAYER_START,
        DEFAULT_MAX_CHUNKS,
        DEFAULT_MODEL_NAME,
        DEFAULT_POOLING,
        SAMPLE_RATE,
        setup_logging,
    )
    from layout import group_ids_from_paths, splits_from_paths, track_ids_from_paths

logger = logging.getLogger(__name__)
app = typer.Typer(help="Train a scikit-learn binary classifier from artifacts/features.npz.")


class ClassifierType(StrEnum):
    """Supported binary classifier types."""

    LOGREG = "logreg"
    SVC = "svc"


@dataclass(frozen=True, slots=True)
class FeatureCache:
    """Cached audio embeddings plus the backbone/chunk/pooling metadata used to extract them."""

    features: np.ndarray
    labels: np.ndarray
    paths: np.ndarray
    track_ids: np.ndarray
    group_ids: np.ndarray
    model_name: str
    sample_rate: int
    chunk_sec: float
    max_chunks: int
    layer_start: int
    layer_end: int
    pooling: str


def load_feature_cache(features_path: Path) -> FeatureCache:
    """Load cached features and extraction metadata from artifacts/features.npz."""
    if not features_path.exists():
        raise FileNotFoundError(
            f"Feature cache not found at '{features_path}'. Run src.extract first."
        )

    with np.load(features_path, allow_pickle=False) as data:
        for key in ("features", "labels", "paths"):
            if key not in data:
                raise ValueError(
                    f"Invalid feature cache '{features_path}': missing '{key}'. "
                    "Re-run src.extract to regenerate the cache."
                )
        features = np.asarray(data["features"], dtype=np.float32)
        labels = np.asarray(data["labels"], dtype=np.int64)
        paths = np.asarray(data["paths"], dtype=str)
        track_ids = (
            np.asarray(data["track_ids"], dtype=str)
            if "track_ids" in data
            else track_ids_from_paths(paths).astype(str)
        )
        group_ids = (
            np.asarray(data["group_ids"], dtype=str)
            if "group_ids" in data
            else group_ids_from_paths(paths).astype(str)
        )
        model_name = str(data["model_name"].item()) if "model_name" in data else DEFAULT_MODEL_NAME
        sample_rate = int(data["sample_rate"].item()) if "sample_rate" in data else SAMPLE_RATE
        chunk_sec = float(data["chunk_sec"].item()) if "chunk_sec" in data else DEFAULT_CHUNK_SEC
        max_chunks = int(data["max_chunks"].item()) if "max_chunks" in data else DEFAULT_MAX_CHUNKS
        layer_start = (
            int(data["layer_start"].item()) if "layer_start" in data else DEFAULT_LAYER_START
        )
        layer_end = int(data["layer_end"].item()) if "layer_end" in data else DEFAULT_LAYER_END
        pooling = str(data["pooling"].item()) if "pooling" in data else DEFAULT_POOLING.value

    if features.ndim != 2 or labels.ndim != 1 or len(features) != len(labels):
        raise ValueError(
            f"Inconsistent feature/label shapes: features={features.shape}, labels={labels.shape}."
        )
    if len(paths) != len(labels):
        raise ValueError(
            f"Inconsistent path/label counts: paths={len(paths)}, labels={len(labels)}."
        )
    unique_labels = set(np.unique(labels).tolist())
    if unique_labels != {0, 1}:
        raise ValueError(f"Expected binary labels {{0, 1}}, got {sorted(unique_labels)}.")

    return FeatureCache(
        features=features,
        labels=labels,
        paths=paths,
        track_ids=track_ids,
        group_ids=group_ids,
        model_name=model_name,
        sample_rate=sample_rate,
        chunk_sec=chunk_sec,
        max_chunks=max_chunks,
        layer_start=layer_start,
        layer_end=layer_end,
        pooling=pooling,
    )


def compute_track_sample_weights(paths: np.ndarray) -> np.ndarray:
    """Assign each chunk weight 1 / n_chunks(track) so every track carries equal weight."""
    counts = Counter(str(p) for p in paths)
    return np.asarray([1.0 / counts[str(p)] for p in paths], dtype=np.float64)


def aggregate_track_scores(
    paths: np.ndarray,
    labels: np.ndarray,
    chunk_probs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Average chunk-level probabilities per audio file to produce track-level scores."""
    buckets: dict[str, list[tuple[int, float]]] = {}
    for path, label, prob in zip(paths, labels, chunk_probs, strict=True):
        buckets.setdefault(str(path), []).append((int(label), float(prob)))

    track_paths: list[str] = []
    track_labels: list[int] = []
    track_scores: list[float] = []
    for path in sorted(buckets):
        items = buckets[path]
        track_paths.append(path)
        track_labels.append(items[0][0])
        track_scores.append(float(np.mean([prob for _, prob in items])))

    return (
        np.asarray(track_labels, dtype=np.int64),
        np.asarray(track_scores, dtype=np.float64),
        track_paths,
    )


def grouped_train_val_split(
    labels: np.ndarray,
    groups: np.ndarray,
    val_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Split indices so whole groups stay together, keeping both classes balanced."""
    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    train_groups: list[str] = []
    val_groups: list[str] = []

    for label in (0, 1):
        class_mask = labels == label
        class_groups = np.unique(groups[class_mask])
        if len(class_groups) < 2:
            raise ValueError(
                f"Class {label} has {len(class_groups)} group(s); a grouped split needs at "
                "least two tracks/folders per class."
            )

        shuffled = np.array(class_groups, copy=True)
        rng.shuffle(shuffled)
        held_out = max(1, int(round(len(shuffled) * val_ratio)))
        held_out = min(held_out, len(shuffled) - 1)
        val_group_set = set(shuffled[:held_out].tolist())
        is_val = class_mask & np.isin(groups, list(val_group_set))

        val_indices.extend(np.flatnonzero(is_val).tolist())
        train_indices.extend(np.flatnonzero(class_mask & ~is_val).tolist())
        val_groups.extend(sorted(str(g) for g in val_group_set))
        train_groups.extend(sorted(str(g) for g in set(shuffled[held_out:].tolist())))

    if not train_indices or not val_indices:
        raise ValueError("Grouped split produced an empty train or validation set.")

    return (
        np.asarray(sorted(train_indices), dtype=np.int64),
        np.asarray(sorted(val_indices), dtype=np.int64),
        train_groups,
        val_groups,
    )


def build_classifier(
    classifier_type: ClassifierType,
    c_value: float,
    balanced: bool,
    seed: int,
) -> LogisticRegression | SVC:
    """Instantiate the configured scikit-learn binary classifier."""
    class_weight = "balanced" if balanced else None
    if classifier_type is ClassifierType.LOGREG:
        return LogisticRegression(
            C=c_value,
            max_iter=2000,
            class_weight=class_weight,
            random_state=seed,
        )
    return SVC(
        C=c_value,
        kernel="rbf",
        probability=True,
        class_weight=class_weight,
        random_state=seed,
    )


def hash_feature_split(
    paths: np.ndarray,
    labels: np.ndarray,
    features: np.ndarray,
) -> str:
    """Compute a deterministic SHA-256 digest over a feature split (paths, labels, embeddings)."""
    if len(paths) == 0:
        return ""
    norm_paths = [str(p).replace("\\", "/") for p in paths]
    order = sorted(range(len(norm_paths)), key=lambda i: (norm_paths[i], int(labels[i])))
    digest = hashlib.sha256()
    for idx in order:
        digest.update(f"{norm_paths[idx]}\t{int(labels[idx])}\n".encode())
        digest.update(np.ascontiguousarray(features[idx], dtype="<f4").tobytes())
    return digest.hexdigest()


def _count_split_tracks(paths: np.ndarray, labels: np.ndarray) -> tuple[int, int, int]:
    """Return (total_tracks, pos_tracks, neg_tracks) deduplicated by track path."""
    by_path = {str(p): int(y) for p, y in zip(paths, labels, strict=True)}
    pos = sum(1 for y in by_path.values() if y == 1)
    total = len(by_path)
    return total, pos, total - pos


def summarize_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: list[float],
) -> dict[str, dict[str, float | int]]:
    """Compute precision, recall, F1, and predicted positive count at each threshold."""
    out: dict[str, dict[str, float | int]] = {}
    for threshold in thresholds:
        preds = (y_prob >= threshold).astype(np.int64)
        out[f"{threshold:.2f}"] = {
            "precision": round(float(precision_score(y_true, preds, zero_division=0)), 6),
            "recall": round(float(recall_score(y_true, preds, zero_division=0)), 6),
            "f1": round(float(f1_score(y_true, preds, zero_division=0)), 6),
            "pred_pos": int(np.sum(preds == 1)),
        }
    return out


def append_train_history(history_path: Path, record: dict[str, Any]) -> None:
    """Best-effort append of one training run summary to a JSONL analysis log."""
    try:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.warning("Could not append training history to '%s': %s", history_path, exc)


def evaluate_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: list[float],
) -> dict[str, Any]:
    """Print track-level validation metrics and return a structured summary dict."""
    default_pred = (y_prob >= 0.5).astype(np.int64)
    precision = float(precision_score(y_true, default_pred, zero_division=0))
    recall = float(recall_score(y_true, default_pred, zero_division=0))
    f1 = float(f1_score(y_true, default_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))

    val_pos = int(np.sum(y_true == 1))
    val_neg = int(np.sum(y_true == 0))
    per_threshold = summarize_thresholds(y_true, y_prob, thresholds)

    typer.echo("")
    typer.echo("=" * 68)
    typer.echo(f"Validation Set Summary (tracks={len(y_true)}, pos={val_pos}, neg={val_neg})")
    typer.echo("-" * 68)
    typer.echo(f"  Precision (@0.50) : {precision:.4f}")
    typer.echo(f"  Recall    (@0.50) : {recall:.4f}")
    typer.echo(f"  F1 Score  (@0.50) : {f1:.4f}")
    typer.echo(f"  ROC-AUC           : {roc_auc:.4f}")
    typer.echo(f"  PR-AUC            : {pr_auc:.4f}")
    typer.echo("-" * 68)
    typer.echo(
        f"{'Threshold':>10} | {'Precision':>10} | {'Recall':>10} | {'F1':>10} | {'Pred Pos':>10}"
    )
    typer.echo("-" * 68)

    for threshold in thresholds:
        row = per_threshold[f"{threshold:.2f}"]
        typer.echo(
            f"{threshold:10.2f} | {row['precision']:10.4f} | {row['recall']:10.4f} | "
            f"{row['f1']:10.4f} | {int(row['pred_pos']):10d}"
        )

    typer.echo("=" * 68)
    typer.echo("")
    return {
        "tracks": int(len(y_true)),
        "pos": val_pos,
        "neg": val_neg,
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "precision_at_0.50": round(precision, 6),
        "recall_at_0.50": round(recall, 6),
        "f1_at_0.50": round(f1, 6),
        "thresholds": per_threshold,
    }


def parse_thresholds(raw: str) -> list[float]:
    """Parse a comma-separated list of confidence thresholds in (0, 1)."""
    values: list[float] = []
    for token in raw.split(","):
        stripped = token.strip()
        if not stripped:
            continue
        val = float(stripped)
        if not 0.0 < val < 1.0:
            raise typer.BadParameter(f"Threshold must be between 0 and 1, got {val}.")
        values.append(val)
    if not values:
        raise typer.BadParameter("At least one threshold must be provided.")
    return values


@app.command()
def main(
    features_path: Path = typer.Option(
        Path("artifacts/features.npz"),
        "--features",
        "-f",
        help="Path to cached .npz features generated by src.extract.",
    ),
    model_output: Path = typer.Option(
        Path("artifacts/clf.joblib"),
        "--output",
        "-o",
        help="Output path for the persisted scikit-learn classifier.",
    ),
    classifier_type: ClassifierType = typer.Option(
        ClassifierType.SVC,
        "--classifier",
        "-c",
        case_sensitive=False,
        help="Binary classifier algorithm: 'svc' (RBF, default) or 'logreg'.",
    ),
    c_value: float = typer.Option(
        1.0,
        "--C",
        min=1e-4,
        help="Regularization strength parameter C.",
    ),
    balanced: bool = typer.Option(
        True,
        "--balanced/--no-balanced",
        help="Use class_weight='balanced' to handle pos/neg imbalance.",
    ),
    val_ratio: float = typer.Option(
        0.2,
        "--val-ratio",
        min=0.05,
        max=0.5,
        help="Fraction of groups held out per class for validation (default 0.2).",
    ),
    thresholds: str = typer.Option(
        "0.4,0.5,0.7,0.85,0.9",
        "--thresholds",
        help="Comma-separated confidence thresholds to evaluate on validation.",
    ),
    refit_full: bool = typer.Option(
        False,
        "--refit-full/--no-refit-full",
        help="Refit the final classifier on 100% of train samples after validation.",
    ),
    seed: int = typer.Option(
        42,
        "--seed",
        help="Random seed for reproducible splitting and training.",
    ),
    log_level: str = typer.Option("INFO", "--log-level", help="Logging verbosity."),
) -> None:
    """Train a binary classifier on cached features, evaluate, and persist clf.joblib."""
    setup_logging(log_level)
    parsed_thresholds = parse_thresholds(thresholds)

    cache = load_feature_cache(features_path)
    split_ids = splits_from_paths(cache.paths)
    train_mask = split_ids == "train"
    eval_mask = split_ids == "eval"

    if not train_mask.any():
        logger.error("Feature cache contains no 'train' samples.")
        raise typer.Exit(code=1)

    train_features = cache.features[train_mask]
    train_labels = cache.labels[train_mask]
    train_paths = cache.paths[train_mask]
    train_groups_all = cache.group_ids[train_mask]

    eval_features = cache.features[eval_mask]
    eval_labels = cache.labels[eval_mask]
    eval_paths = cache.paths[eval_mask]

    n_train_tracks = len(set(train_paths.tolist()))
    n_eval_tracks = len(set(eval_paths.tolist()))
    logger.info(
        "Loaded '%s' | backbone=%s | dim=%d | layers=%d..%d | pooling=%s | "
        "train: %d tracks (%d chunks) | eval: %d tracks (%d chunks)",
        features_path,
        cache.model_name,
        cache.features.shape[1],
        cache.layer_start,
        cache.layer_end,
        cache.pooling,
        n_train_tracks,
        int(train_mask.sum()),
        n_eval_tracks,
        int(eval_mask.sum()),
    )

    train_idx, val_idx, train_group_names, val_group_names = grouped_train_val_split(
        train_labels,
        train_groups_all,
        val_ratio=val_ratio,
        seed=seed,
    )
    x_train, x_val = train_features[train_idx], train_features[val_idx]
    y_train, y_val = train_labels[train_idx], train_labels[val_idx]
    p_train, p_val = train_paths[train_idx], train_paths[val_idx]
    w_train = compute_track_sample_weights(p_train)

    logger.info(
        "Grouped split | train: %d chunks (%d groups) | val: %d chunks (%d groups)",
        len(y_train),
        len(train_group_names),
        len(y_val),
        len(val_group_names),
    )

    clf: Any = build_classifier(
        classifier_type=classifier_type,
        c_value=c_value,
        balanced=balanced,
        seed=seed,
    )
    logger.info("Training %s (C=%.4g, balanced=%s)...", classifier_type.value, c_value, balanced)
    clf.fit(x_train, y_train, sample_weight=w_train)

    pos_index = int(np.where(clf.classes_ == 1)[0][0])
    val_chunk_probs = clf.predict_proba(x_val)[:, pos_index]
    val_track_y, val_track_scores, _ = aggregate_track_scores(p_val, y_val, val_chunk_probs)
    val_summary = evaluate_thresholds(val_track_y, val_track_scores, parsed_thresholds)

    if refit_full:
        logger.info(
            "Refitting %s on all %d train tracks (%d chunks)...",
            classifier_type.value,
            n_train_tracks,
            len(train_labels),
        )
        clf = build_classifier(
            classifier_type=classifier_type,
            c_value=c_value,
            balanced=balanced,
            seed=seed,
        )
        clf.fit(
            train_features, train_labels, sample_weight=compute_track_sample_weights(train_paths)
        )
        pos_index = int(np.where(clf.classes_ == 1)[0][0])

    model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_output)
    trained_at = datetime.now(UTC).isoformat(timespec="seconds")
    meta_path = model_output.with_suffix(".meta.json")
    meta_path.write_text(
        json.dumps(
            {
                "backbone": cache.model_name,
                "sample_rate": cache.sample_rate,
                "chunk_sec": cache.chunk_sec,
                "max_chunks": cache.max_chunks,
                "layer_start": cache.layer_start,
                "layer_end": cache.layer_end,
                "pooling": cache.pooling,
                "features": str(features_path),
                "classifier": classifier_type.value,
                "tracks": n_train_tracks,
                "chunks": int(len(train_labels)),
                "trained_at": trained_at,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Saved classifier to '%s' (meta: '%s').", model_output, meta_path)

    eval_summary: dict[str, Any] | None = None
    if eval_mask.any() and len(np.unique(eval_labels)) == 2:
        try:
            from src.eval import evaluate_pool, print_report
        except ModuleNotFoundError:
            from eval import evaluate_pool, print_report

        eval_chunk_probs = clf.predict_proba(eval_features)[:, pos_index]
        eval_track_y, eval_track_scores, _ = aggregate_track_scores(
            eval_paths, eval_labels, eval_chunk_probs
        )
        if len(np.unique(eval_track_y)) == 2:
            pool_metrics = evaluate_pool(eval_track_scores, eval_track_y)
            print_report("Frozen Evaluation Pool", pool_metrics)
            eval_summary = {
                "sha256": hash_feature_split(eval_paths, eval_labels, eval_features),
                "tracks": int(pool_metrics["n"]),
                "pos": int(pool_metrics["pos"]),
                "neg": int(pool_metrics["neg"]),
                "chunks": int(len(eval_labels)),
                "auc": round(float(pool_metrics["auc"]), 6),
                "ap": round(float(pool_metrics["ap"]), 6),
                "recall_at_0.50": round(float(pool_metrics["recall_at_threshold"]), 6),
                **{
                    k: round(float(pool_metrics[k]), 6)
                    for k in ("p@10", "p@20", "p@50", "p@100")
                    if k in pool_metrics
                },
                "thresholds": summarize_thresholds(
                    eval_track_y, eval_track_scores, parsed_thresholds
                ),
            }

    train_tracks_n, train_pos_n, train_neg_n = _count_split_tracks(train_paths, train_labels)
    train_sha = hash_feature_split(train_paths, train_labels, train_features)
    history_path = model_output.parent / "train_history.jsonl"
    append_train_history(
        history_path,
        {
            "trained_at": trained_at,
            "model": str(model_output),
            "features": str(features_path),
            "backbone": {
                "name": cache.model_name,
                "dim": int(cache.features.shape[1]),
                "chunk_sec": cache.chunk_sec,
                "max_chunks": cache.max_chunks,
                "layer_start": cache.layer_start,
                "layer_end": cache.layer_end,
                "pooling": cache.pooling,
            },
            "config": {
                "classifier": classifier_type.value,
                "C": c_value,
                "balanced": balanced,
                "val_ratio": val_ratio,
                "refit_full": refit_full,
                "seed": seed,
            },
            "train": {
                "sha256": train_sha,
                "tracks": train_tracks_n,
                "pos": train_pos_n,
                "neg": train_neg_n,
                "chunks": int(len(train_labels)),
            },
            "val": val_summary,
            "eval": eval_summary,
        },
    )
    eval_sha_short = eval_summary["sha256"][:12] if eval_summary else "-"
    logger.info(
        "Logged run to '%s' (train_sha=%s, eval_sha=%s).",
        history_path,
        train_sha[:12],
        eval_sha_short,
    )


if __name__ == "__main__":
    app()
