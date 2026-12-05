"""Run FAD-CLAP pairwise comparisons with duration-matched toot selection.

For each cross-organ pair the script considers all available toots (1–3)
for both files and picks the combination whose trimmed durations best
match, subject to a minimum duration required by the CLAP model.
"""

import csv
import logging
import wave
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path

from marcussen.compare import (
    _cache_embeddings_for_files,
    _embedding_distance,
    _load_embedding,
    _load_fadtk_model,
)
from marcussen.dataset import MarcussenDataset
from marcussen.parsing import ParsedItem

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
METRIC = "fad_clap_music"
MIN_CLAP_DURATION_S = 1.0
TOOT_INDICES = (1, 2, 3)
OUTPUT_ROOT = Path("outputs/listening_experiment_pairs_raw/wav")
OUTPUT_CSV = Path("outputs/fad_clap_music_raw_full_dataset.csv")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _wav_duration_s(path: str) -> float:
    with wave.open(path, "r") as w:
        return w.getnframes() / w.getframerate()


def _toot_path(base_path: str, from_toot: int, to_toot: int) -> Path:
    """Derive a toot-N path from an existing toot-M path."""
    p = Path(base_path)
    new_path = Path(
        str(p).replace(f"/toot_{from_toot}/", f"/toot_{to_toot}/")
                .replace(f"__toot{from_toot}__", f"__toot{to_toot}__")
    )
    return new_path


def _build_toot_durations(items: list[ParsedItem]) -> dict[str, dict[int, tuple[str, float]]]:
    """Build a mapping: source_stem -> {toot_index: (path, duration)}.

    Uses toot-1 items as the reference and derives toot-2/3 paths.
    """
    lookup: dict[str, dict[int, tuple[str, float]]] = {}
    for item in items:
        stem = Path(item.path).stem.split("__toot")[0]
        toots: dict[int, tuple[str, float]] = {}
        for ti in TOOT_INDICES:
            p = _toot_path(item.path, from_toot=1, to_toot=ti)
            if p.exists():
                dur = _wav_duration_s(str(p))
                toots[ti] = (str(p), dur)
        lookup[stem] = toots
    return lookup


def _select_best_toots(
    toots_a: dict[int, tuple[str, float]],
    toots_b: dict[int, tuple[str, float]],
) -> tuple[str, str, int, int] | None:
    """Pick toot indices for a pair that minimises duration difference.

    Both toots must be >= MIN_CLAP_DURATION_S. Returns
    (path_a, path_b, toot_idx_a, toot_idx_b) or None if no valid combo.
    """
    best = None
    best_diff = float("inf")
    for (ti_a, (pa, da)), (ti_b, (pb, db)) in product(
        toots_a.items(), toots_b.items()
    ):
        if da < MIN_CLAP_DURATION_S or db < MIN_CLAP_DURATION_S:
            continue
        diff = abs(da - db)
        if diff < best_diff:
            best_diff = diff
            best = (pa, pb, ti_a, ti_b)
    return best


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    # Load toot-1 dataset for metadata / grouping
    dataset = MarcussenDataset(str(OUTPUT_ROOT / "toot_1"))
    all_items = dataset.flat_items_list()
    filtered_items = [
        item for item in all_items if getattr(item, "meta", None) is not None
    ]

    # Group by family + registration + division + pitch
    grouped: dict[tuple, list[ParsedItem]] = defaultdict(list)
    for item in filtered_items:
        key = (
            item.meta.get("family", "unknown"),
            item.meta.get("registration_raw", "unknown"),
            item.meta.get("division", "unknown"),
            item.meta.get("pitch", "unknown"),
        )
        grouped[key].append(item)

    # Pre-compute toot duration lookup
    logger.info("Building toot duration lookup...")
    toot_durations = _build_toot_durations(filtered_items)

    # Collect all file paths that might be used (for embedding pre-caching)
    all_paths: set[str] = set()
    for toots in toot_durations.values():
        for path, dur in toots.values():
            if dur >= MIN_CLAP_DURATION_S:
                all_paths.add(path)

    # Load model and pre-cache embeddings
    logger.info("Loading %s model...", METRIC)
    fad = _load_fadtk_model(METRIC)
    _cache_embeddings_for_files(fad, sorted(all_paths))

    # Load all embeddings into memory
    logger.info("Loading %d cached embeddings into memory...", len(all_paths))
    embeddings: dict[str, any] = {}
    for path in all_paths:
        embeddings[path] = _load_embedding(fad, path)

    # Run pairwise comparisons
    fieldnames = [
        "family", "division", "registration_raw", "pitch", "mic_location",
        "organ_a", "organ_b", "metric", "score", "status", "error",
        "path_a", "path_b", "toot_a", "toot_b", "group_id",
    ]

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    error_rows = 0
    skipped_short = 0

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for key, items in grouped.items():
            if len(items) < 2:
                continue
            # Cross-organ pairs: all pairs with different organ_id
            organ_ids = {item.meta.get("organ_id", "") for item in items}
            if len(organ_ids) < 2:
                continue

            for i, item_a in enumerate(items):
                for item_b in items[i + 1 :]:
                    if item_a.meta.get("organ_id") == item_b.meta.get("organ_id"):
                        continue

                    stem_a = Path(item_a.path).stem.split("__toot")[0]
                    stem_b = Path(item_b.path).stem.split("__toot")[0]
                    toots_a = toot_durations.get(stem_a, {})
                    toots_b = toot_durations.get(stem_b, {})

                    selection = _select_best_toots(toots_a, toots_b)

                    row = {
                        "family": item_a.meta.get("family", ""),
                        "division": item_a.meta.get("division", ""),
                        "registration_raw": item_a.meta.get("registration_raw", ""),
                        "pitch": item_a.meta.get("pitch", ""),
                        "mic_location": item_a.meta.get("mic_location", ""),
                        "organ_a": item_a.meta.get("organ_id", ""),
                        "organ_b": item_b.meta.get("organ_id", ""),
                        "metric": METRIC,
                        "score": "",
                        "status": "ok",
                        "error": "",
                        "path_a": "",
                        "path_b": "",
                        "toot_a": "",
                        "toot_b": "",
                        "group_id": "|".join(str(k) for k in key),
                    }

                    if selection is None:
                        row["status"] = "error"
                        row["error"] = (
                            f"No toot combination >= {MIN_CLAP_DURATION_S}s "
                            f"for {stem_a} vs {stem_b}"
                        )
                        skipped_short += 1
                    else:
                        path_a, path_b, ti_a, ti_b = selection
                        row["path_a"] = path_a
                        row["path_b"] = path_b
                        row["toot_a"] = ti_a
                        row["toot_b"] = ti_b

                        try:
                            emb_a = embeddings[path_a]
                            emb_b = embeddings[path_b]
                            score = _embedding_distance(emb_a, emb_b)
                            row["score"] = f"{score:.8f}"
                        except Exception as exc:
                            row["status"] = "error"
                            row["error"] = f"{type(exc).__name__}: {exc}"
                            error_rows += 1

                    writer.writerow(row)
                    rows_written += 1
                    if rows_written % 50 == 0:
                        handle.flush()

    logger.info(
        "Done: rows=%d errors=%d skipped_short=%d out=%s",
        rows_written, error_rows, skipped_short, OUTPUT_CSV,
    )
    print(f"Comparison done! rows={rows_written} errors={error_rows} "
          f"skipped_short={skipped_short}")


if __name__ == "__main__":
    main()
