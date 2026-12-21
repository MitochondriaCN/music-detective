"""Fixed-benchmark evaluation on the frozen data/eval split (track-level metrics)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import typer
from sklearn.metrics import average_precision_score, roc_auc_score

try:
    from src.backbone import setup_logging
    from src.layout import splits_from_paths
    from src.train import aggregate_track_scores, load_feature_cache
except ModuleNotFoundError:
    from backbone import setup_logging
    from layout import splits_from_paths
    from train import aggregate_track_scores, load_feature_cache

logger = logging.getLogger(__name__)
app = typer.Typer(help="Evaluate artifacts/clf.joblib on the frozen data/eval split.")

OPERATING_THRESHOLD = 0.50


def evaluate_pool(
    scores: np.ndarray,
    labels: np.ndarray,
    ks: tuple[int, ...] = (10, 20, 50, 100),
    recall_threshold: float = OPERATING_THRESHOLD,
) -> dict[str, Any]:
    """Compute track-level ranking metrics that stay comparable while eval is frozen."""
    order = np.argsort(scores)[::-1]
    positives = int(np.sum(labels == 1))
    result: dict[str, Any] = {
        "n": int(len(labels)),
        "pos": positives,
        "neg": int(len(labels)) - positives,
        "auc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
        "recall_at_threshold": float(np.mean(scores[labels == 1] >= recall_threshold)),
        "threshold": recall_threshold,
    }
    for k in ks:
        if len(labels) >= k:
            result[f"p@{k}"] = float(np.mean(labels[order[:k]]))
    return result


def sweep_thresholds(
    labels: np.ndarray, scores: np.ndarray, thresholds: list[float]
) -> list[dict[str, float]]:
    """Precision/recall/F1 at each candidate operating threshold."""
    rows: list[dict[str, float]] = []
    for threshold in thresholds:
        pred = scores >= threshold
        tp = int(np.sum(pred & (labels == 1)))
        fp = int(np.sum(pred & (labels == 0)))
        fn = int(np.sum(~pred & (labels == 1)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "threshold": threshold,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "pred_pos": float(tp + fp),
            }
        )
    return rows


def print_threshold_sweep(rows: list[dict[str, float]]) -> None:
    """Print the operating-threshold table."""
    typer.echo("")
    typer.echo("Threshold sweep (frozen eval pool, track-level)")
    typer.echo("-" * 60)
    typer.echo(
        f"{'Threshold':>10} | {'Precision':>10} | {'Recall':>8} | {'F1':>8} | {'PredPos':>8}"
    )
    typer.echo("-" * 60)
    for row in rows:
        typer.echo(
            f"{row['threshold']:10.2f} | {row['precision']:10.4f} | {row['recall']:8.4f} | "
            f"{row['f1']:8.4f} | {int(row['pred_pos']):8d}"
        )
    typer.echo("-" * 60)


def print_report(name: str, result: dict[str, Any]) -> None:
    typer.echo("")
    typer.echo("=" * 72)
    typer.echo(f"{name} (tracks={result['n']}, pos={result['pos']}, neg={result['neg']})")
    typer.echo("-" * 72)
    typer.echo(f"  ROC-AUC            : {result['auc']:.4f}")
    typer.echo(f"  PR-AUC             : {result['ap']:.4f}")
    for key in ("p@10", "p@20", "p@50", "p@100"):
        if key in result:
            typer.echo(f"  {key.upper():<18} : {result[key]:.4f}")
    typer.echo(f"  Recall @ {result['threshold']:.2f}       : {result['recall_at_threshold']:.4f}")
    typer.echo("=" * 72)
    typer.echo("")


def compare_to_baseline(result: dict[str, Any], baseline: dict[str, Any]) -> None:
    """Print metric deltas against a stored baseline, flagging regressions."""
    typer.echo("Delta vs baseline:")
    for key in ("auc", "ap", "p@10", "p@20", "p@50", "p@100", "recall_at_threshold"):
        if key in result and key in baseline:
            delta = result[key] - baseline[key]
            flag = "REGRESSION" if delta < -0.01 else ""
            typer.echo(f"  {key:<20} {delta:+.4f} {flag}".rstrip())
    typer.echo("")


@app.command()
def main(
    features_path: Path = typer.Option(Path("artifacts/features.npz"), "--features", "-f"),
    model_path: Path = typer.Option(Path("artifacts/clf.joblib"), "--model", "-m"),
    baseline_path: Path = typer.Option(
        Path("artifacts/eval_baseline.json"),
        "--baseline",
        "-b",
        help="Optional JSON baseline written by a previous run; deltas are printed when present.",
    ),
    save_baseline: bool = typer.Option(
        False, "--save-baseline", help="Overwrite the baseline with this run's numbers."
    ),
    recall_threshold: float = typer.Option(
        OPERATING_THRESHOLD,
        "--recall-threshold",
        min=0.0,
        max=1.0,
        help="Operating threshold used for the reported recall.",
    ),
    sweep: bool = typer.Option(
        False, "--sweep", help="Print a precision/recall/F1 table over candidate thresholds."
    ),
    sweep_thresholds_raw: str = typer.Option(
        "0.3,0.4,0.5,0.6,0.65,0.7,0.75,0.8,0.85,0.9",
        "--sweep-thresholds",
        help="Comma-separated thresholds used by --sweep.",
    ),
    log_level: str = typer.Option("INFO", "--log-level"),
) -> None:
    """Score the frozen eval pool with the persisted classifier and print stable metrics."""
    setup_logging(log_level)

    cache = load_feature_cache(features_path)
    clf: Any = joblib.load(model_path)
    pos_index = int(np.where(clf.classes_ == 1)[0][0])

    split_ids = splits_from_paths(cache.paths)
    mask = split_ids == "eval"
    if not mask.any():
        logger.error(
            "No cached sample belongs to the eval split; add data/eval/ and re-run extract."
        )
        raise typer.Exit(code=1)

    chunk_scores = clf.predict_proba(cache.features[mask])[:, pos_index]
    eval_y, eval_scores, eval_tracks = aggregate_track_scores(
        cache.paths[mask], cache.labels[mask], chunk_scores
    )

    logger.info(
        "Frozen eval pool: %d tracks (%d chunks) | backbone=%s | layers=%d..%d | pooling=%s | "
        "clf='%s'",
        len(eval_tracks),
        int(mask.sum()),
        cache.model_name,
        cache.layer_start,
        cache.layer_end,
        cache.pooling,
        model_path,
    )

    result: dict[str, Any] | None = None
    frozen_ok = len(np.unique(eval_y)) == 2
    if frozen_ok:
        result = evaluate_pool(eval_scores, eval_y, recall_threshold=recall_threshold)
        print_report("Frozen Evaluation Pool", result)
    else:
        logger.warning("Frozen eval pool has only a single class; skipping report.")

    sweep_values = [float(t) for t in sweep_thresholds_raw.split(",") if t.strip()]
    if sweep and frozen_ok:
        print_threshold_sweep(sweep_thresholds(eval_y, eval_scores, sweep_values))

    if result is not None and baseline_path.exists():
        compare_to_baseline(result, json.loads(baseline_path.read_text(encoding="utf-8")))
    if result is not None and save_baseline:
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        logger.info("Saved baseline to '%s'.", baseline_path)


if __name__ == "__main__":
    app()
