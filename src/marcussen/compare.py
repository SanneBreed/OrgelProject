"""Pairwise comparison runner with streaming CSV output."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

import numpy as np
from tqdm.auto import tqdm

from .dataset import MarcussenDataset
from .parsing import ParsedItem
from .pairs import cross_organ_pair_count, iter_cross_organ_pairs

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model registry — maps metric name to fadtk ModelLoader constructor
# ---------------------------------------------------------------------------
_FADTK_METRIC_MODELS: dict[str, tuple[str, dict[str, Any]]] = {
    "fad_clap_music": ("CLAPLaionModel", {"type": "music"}),
    "fad_clap_audio": ("CLAPLaionModel", {"type": "audio"}),
    "fad_vggish": ("VGGishModel", {}),
    "fad_mert_95m": ("MERTModel", {}),
}


def _load_fadtk_model(metric: str):
    """Load and return a FrechetAudioDistance instance for the given metric."""
    import fadtk

    if metric not in _FADTK_METRIC_MODELS:
        raise ValueError(f"Unknown fadtk metric: {metric!r}")

    cls_name, kwargs = _FADTK_METRIC_MODELS[metric]
    model_cls = getattr(fadtk, cls_name)
    ml = model_cls(**kwargs) if kwargs else model_cls()
    fad = fadtk.FrechetAudioDistance(ml, audio_load_worker=1, load_model=True)
    return fad


def _cache_embeddings_for_files(fad, file_paths: list[str]) -> None:
    """Pre-compute and cache embeddings for all audio files."""
    uncached = []
    for path in file_paths:
        from fadtk import get_cache_embedding_path
        cache = get_cache_embedding_path(fad.ml.name, path)
        if not cache.exists():
            uncached.append(path)

    if not uncached:
        logger.info("All %d embeddings already cached", len(file_paths))
        return

    logger.info("Computing embeddings for %d files (%d already cached)...",
                len(uncached), len(file_paths) - len(uncached))

    progress = tqdm(total=len(uncached), desc="Computing embeddings", unit="file")
    for path in uncached:
        progress.set_postfix_str(Path(path).name[-40:], refresh=True)
        fad.cache_embedding_file(path)
        progress.update(1)
    progress.close()


def _load_embedding(fad, file_path: str) -> np.ndarray:
    """Load a cached embedding for a single file."""
    from fadtk import get_cache_embedding_path
    cache = get_cache_embedding_path(fad.ml.name, file_path)
    return np.load(cache)


_MIN_EMBEDDING_FRAMES = 2


def _embedding_distance(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Compute Frechet distance between two single-file embeddings.

    Each embedding is a (T, D) matrix of frame-level features. We compute
    per-file statistics (mean, covariance) and then Frechet distance.

    Raises ValueError when either embedding has fewer than
    ``_MIN_EMBEDDING_FRAMES`` frames, since a meaningful covariance
    matrix (and therefore Frechet distance) cannot be computed from a
    single observation.
    """
    from fadtk import calc_frechet_distance

    for label, emb in (("a", emb_a), ("b", emb_b)):
        if emb.ndim < 2 or emb.shape[0] < _MIN_EMBEDDING_FRAMES:
            raise ValueError(
                f"Embedding {label} has only {emb.shape[0]} frame(s); "
                f"need >= {_MIN_EMBEDDING_FRAMES} for Frechet distance"
            )

    mu_a = np.mean(emb_a, axis=0)
    cov_a = np.cov(emb_a, rowvar=False)
    mu_b = np.mean(emb_b, axis=0)
    cov_b = np.cov(emb_b, rowvar=False)

    return float(calc_frechet_distance(mu_a, cov_a, mu_b, cov_b))


def _placeholder_distance(item_a: ParsedItem, item_b: ParsedItem) -> float:
    """Return a constant placeholder score."""
    import librosa
    y_a, sr_a = librosa.load(item_a.path, sr=None, mono=True)
    y_b, sr_b = librosa.load(item_b.path, sr=None, mono=True)
    _ = (y_a, sr_a, y_b, sr_b)
    return 999.0


def compare_pair(
    item_a: ParsedItem,
    item_b: ParsedItem,
    metric: str = "placeholder",
    *,
    _fad=None,
    _embeddings: dict[str, np.ndarray] | None = None,
) -> float:
    """Compute one pairwise comparison score.

    When _fad and _embeddings are provided, uses pre-cached embeddings
    instead of spawning subprocesses.
    """
    if metric == "placeholder":
        return _placeholder_distance(item_a, item_b)

    if metric in _FADTK_METRIC_MODELS:
        if _embeddings is None:
            raise RuntimeError(
                f"Metric {metric!r} requires pre-cached embeddings. "
                "Use run_within_group() which handles this automatically."
            )
        emb_a = _embeddings[item_a.path]
        emb_b = _embeddings[item_b.path]
        return _embedding_distance(emb_a, emb_b)

    raise ValueError(f"Unsupported metric: {metric!r}")


def run_within_group(
    dataset: MarcussenDataset,
    out_csv_path: str | Path,
    metric: str = "placeholder",
    max_pairs: int | None = None,
) -> dict[str, Any]:
    """Compare cross-organ pairs within each metadata class and stream CSV rows."""
    if max_pairs is not None and max_pairs < 0:
        raise ValueError("max_pairs must be >= 0")

    out_path = Path(out_csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    grouped = dataset.class_groups()

    # --- Pre-load fadtk model and cache embeddings if using a FAD metric ---
    fad = None
    embeddings: dict[str, np.ndarray] | None = None

    if metric in _FADTK_METRIC_MODELS:
        # Collect all unique file paths that will be compared
        all_paths: set[str] = set()
        for items in grouped.values():
            if len(items) >= 2:
                for item in items:
                    all_paths.add(item.path)

        logger.info("Loading %s model...", metric)
        fad = _load_fadtk_model(metric)

        # Pre-compute embeddings for all files (one model load, one pass)
        _cache_embeddings_for_files(fad, sorted(all_paths))

        # Load all embeddings into memory for fast pairwise comparison
        logger.info("Loading %d cached embeddings into memory...", len(all_paths))
        embeddings = {}
        for path in all_paths:
            embeddings[path] = _load_embedding(fad, path)

    # --- Run pairwise comparisons ---
    fieldnames = [
        "family",
        "division",
        "registration_raw",
        "pitch",
        "mic_location",
        "organ_a",
        "organ_b",
        "metric",
        "score",
        "status",
        "error",
        "path_a",
        "path_b",
        "group_id",
    ]

    rows_written = 0
    error_rows = 0
    considered_groups = 0
    total_pairs_available = sum(
        cross_organ_pair_count(items)
        for items in grouped.values()
        if len(items) >= 2
    )
    total_pairs = (
        total_pairs_available
        if max_pairs is None
        else min(total_pairs_available, max_pairs)
    )

    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        with tqdm(total=total_pairs, desc="Comparing pairs", unit="pair") as progress:
            for group_id, items in grouped.items():
                if len(items) < 2:
                    continue
                if max_pairs is not None and rows_written >= max_pairs:
                    break

                considered_groups += 1
                for item_a, item_b in iter_cross_organ_pairs(items):
                    if max_pairs is not None and rows_written >= max_pairs:
                        break
                    row = {
                        "family": item_a.meta.get("family", ""),
                        "division": item_a.meta.get("division", ""),
                        "registration_raw": item_a.meta.get("registration_raw", ""),
                        "pitch": item_a.meta.get("pitch", ""),
                        "mic_location": item_a.meta.get("mic_location", ""),
                        "organ_a": item_a.meta.get("organ_id", ""),
                        "organ_b": item_b.meta.get("organ_id", ""),
                        "metric": metric,
                        "score": "",
                        "status": "ok",
                        "error": "",
                        "path_a": item_a.path,
                        "path_b": item_b.path,
                        "group_id": group_id,
                    }

                    try:
                        score = compare_pair(
                            item_a, item_b, metric=metric,
                            _fad=fad, _embeddings=embeddings,
                        )
                        row["score"] = f"{score:.8f}"
                    except Exception as exc:
                        row["status"] = "error"
                        row["error"] = f"{type(exc).__name__}: {exc}"
                        error_rows += 1

                    writer.writerow(row)
                    rows_written += 1
                    progress.update(1)
                    if rows_written % 50 == 0:
                        handle.flush()

        handle.flush()

    logger.info(
        "Finished compare run: groups=%d rows=%d errors=%d out=%s",
        considered_groups,
        rows_written,
        error_rows,
        out_path,
    )
    return {
        "groups": considered_groups,
        "rows": rows_written,
        "errors": error_rows,
        "out_csv": str(out_path),
    }
