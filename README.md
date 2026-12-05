# marcussen

Minimal Python project for parsing and comparing Marcussen organ recordings from `.flac` filenames.

## Install `uv` (one-time)

macOS/Linux (bash/zsh):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Verify:

```bash
uv --version
```

## Setup (from `pyproject.toml`)

macOS/Linux (bash/zsh):

```bash
uv venv .venv
source .venv/bin/activate
uv sync --extra librosa
```

Windows (PowerShell):

```powershell
uv venv .venv
.\.venv\Scripts\Activate.ps1
uv sync --extra librosa
```

This installs dependencies directly from `pyproject.toml` (including `fadtk`) plus the `librosa` extra used for audio loading and low-level audio processing in comparisons.

`fadtk` is available at [microsoft/fadtk](https://github.com/microsoft/fadtk?tab=readme-ov-file) and provides a machine-learning-based metric between two audio fragments.

## Dataset root

Set a default dataset location with `MARCUSSEN_DATASET_ROOT`.

macOS/Linux (bash/zsh):

```bash
export MARCUSSEN_DATASET_ROOT="Marcussen 1945-1975_FLAC_Dataset"
```

Windows (PowerShell):

```powershell
$env:MARCUSSEN_DATASET_ROOT = "Marcussen 1945-1975_FLAC_Dataset"
```

You can always override with `--root` per command.

## Commands

Parse all files and write `filepath + group key` columns:

```bash
marcussen parse --root "Marcussen 1945-1975_FLAC_Dataset" --out outputs/parsed_group_keys.csv
```

Run within-group pairwise comparisons (streamed row-by-row to CSV):

```bash
marcussen compare --root "Marcussen 1945-1975_FLAC_Dataset" --out outputs/pairs.csv --metric placeholder
```

Run a short debug compare and stop after the first 20 pairs:

```bash
marcussen compare --root "Marcussen 1945-1975_FLAC_Dataset" --out outputs/pairs_debug_20.csv --metric placeholder --max-pairs 20
```

## Preparing the listening dataset

Prepare the listening-experiment dataset. This exports processed toot clips (toots 1, 2, and 3) as WAV files, writes cross-organ pairs, and appends same-organ control pairs at the end of `pairs.csv`:

```bash
marcussen prepare_listening_dataset --root "Marcussen 1945-1975_FLAC_Dataset" --out-dir outputs/listening_experiment_pairs --trim --normalize
```

Export a centered steady-state window after toot detection and trimming:

```bash
marcussen prepare_listening_dataset --root "Marcussen 1945-1975_FLAC_Dataset" --out-dir outputs/listening_experiment_pairs_steady --trim --steady-state-seconds 1.5 --normalize
```

Restrict any command to `CLOSE` microphone recordings only by adding `--close-only`:

```bash
marcussen prepare_listening_dataset --root "Marcussen 1945-1975_FLAC_Dataset" --out-dir outputs/listening_experiment_pairs_close --close-only --trim --normalize
```

For the raw (no pitch correction, no normalization) dataset used by the FAD analysis:

```bash
marcussen prepare_listening_dataset --root "Marcussen 1945-1975_FLAC_Dataset" --out-dir outputs/listening_experiment_pairs_raw --close-only --trim --no-pitch-correct
```

Useful `prepare_listening_dataset` options:

- `--trim` removes leading and trailing silence from each exported clip while preserving internal gaps.
- `--steady-state-seconds N` extracts a centered active window of `N` seconds after trimming.
- `--normalize` peak-normalizes each exported clip to `-1 dBFS`.
- `--no-pitch-correct` disables the per-organ tuning correction.
- `--csv-name NAME.csv` changes the output CSV filename inside `--out-dir`.
- `--max-pairs N` caps the total number of written rows for debugging.
- `--debug-first-50-per-batch` writes only the first 50 rows from each listening batch and prunes unreferenced WAV files.

## Running the FAD/CLAP analysis

Once the raw listening dataset is prepared, run the CLAP-based Frechet Audio Distance analysis:

```bash
python -m marcussen.experiment
```

This reads the prepared toot WAVs from `outputs/listening_experiment_pairs_raw/wav/`, computes CLAP embeddings using `fadtk`, and writes pairwise FAD scores to `outputs/fad_clap_music_raw_full_dataset.csv`.

**Toot selection:** Each source recording contains three repeated toots of the same note and registration. After trimming, toot durations can vary. CLAP requires clips longer than ~1 second to produce enough embedding frames for Frechet distance. For each pair of organs being compared, the experiment script looks at all three toots from both recordings and picks the combination where the two durations are closest, subject to the 1-second minimum. The selected toot indices are recorded in the `toot_a` and `toot_b` columns of the output CSV.

## webMUSHRA test deploy

The webMUSHRA test is hosted on the University of Amsterdam server at
<http://illc-aml-organ.science.uva.nl/>.

To sync the local `src/webMUSHRA/configs` tree to the UvA server over SSH and rebuild its container there, use:

```bash
./scripts/deploy_webmushra_uva.sh
```

For a step-by-step deploy log:

```bash
./scripts/deploy_webmushra_uva.sh --verbose
```

To force a specific SSH key:

```bash
./scripts/deploy_webmushra_uva.sh --identity ~/.ssh/id_rsa --verbose
```

Defaults:

- host: `illc-aml-organ.science.uva.nl`
- app URL: `http://illc-aml-organ.science.uva.nl/`
- SSH user: `njaffe`
- remote directory: `/home/<user>/webMUSHRA`
- container action: `docker compose up -d --build --remove-orphans`

Notes:

- The script syncs `src/webMUSHRA/configs/`, the local Dockerfile and `.dockerignore`, not the entire repository.
- `node_modules/` and macOS metadata are excluded from sync.
- Remote `results/` is preserved by default so a deploy does not overwrite collected test data.
- If you intentionally want to copy local results too, add `--sync-results`.
- Preview the deployment without changing anything by adding `--dry-run`.
- If you do not override `--remote-dir`, the default remote path is `/home/<user>/webMUSHRA`.

Deployment behavior:

- The podman account clones or refreshes its webMUSHRA checkout from the configured repository.
- The script overlays the staged configs, local Dockerfile and `.dockerignore` after that refresh. This preserves the local PHP security image pin even before it is pushed upstream.
- Since SURFcert#122980 (December 2026) the image disables Apache's `/server-status`, returns 404 for any path with a dot segment (`/.git/`, `/.gitignore`), blocks web access to `results/` and hides version numbers. `.dockerignore` keeps `.git` out of the image.
- The existing rootless Apache port and SELinux volume adjustments are applied to those container files.
- Remote collected CSVs are preserved unless `--sync-results` is requested.
- Compose builds with `--pull --no-cache` before recreating the container. If the pinned PHP image is unavailable, the build fails before recreation.
- The Dockerfile requires PHP 8.4.27 for the [21 October 2026 security fixes](https://www.php.net/archive/2026.php#2026-10-21-5). The official Apache image tag must be available before deployment can succeed.

Deployments set `restart: always` for webMUSHRA. When Podman is available, the script also enables the account's `podman-restart.service` so the container returns after a server reboot. This requires lingering to be enabled for the container account; it is already enabled for `podman` on the UvA server.

## Audio Prep

`prepare_listening_dataset` uses the audio-prep pipeline in `src/marcussen/audio_prep.py` to transform each source recording before export.

- Source files are loaded from FLAC and written back out as WAV.
- Before export, the pipeline estimates one global tuning offset per organ.
- For each organ, it uses the fixed tuning reference set `P8` / `Main Division` / `CLOSE` at pitches `C`, `c0`, `c1`, `c2`, and `c3`, estimates a wrapped cents offset for each one, and records those measurements in `organ_tuning_offsets.csv`.
- The median of those five wrapped offsets becomes that organ's global tuning offset.
- Each organ is then pitch-shifted by the negative of its own median offset so it is corrected directly toward the expected note center.
- When toot expansion is enabled, the prep pipeline detects up to three toot regions in each source recording and exports all three.
- The listening-dataset export uses `toot_1` for cross-organ comparisons and `toot_1` plus `toot_2` for same-organ control pairs. The FAD analysis (`experiment.py`) considers all three toots for duration matching.
- The per-clip processing order is: toot detection, optional trim, optional steady-state extraction, pitch correction, optional normalization, WAV write.
- Trimming uses a two-pass approach: it first detects active regions using a peak-referenced power threshold, then refines the threshold relative to the median power of those regions. This prevents loud transients from aggressively trimming quieter sustained content.
- Pitch correction uses `librosa.effects.pitch_shift`.
- Exported filenames include the toot index and any enabled processing steps.
- The output CSV records the exported WAV paths, source toot indices, batch, and `processing_chain` for each pair, and the output directory also contains `organ_tuning_offsets.csv` with the selected per-organ reference measurements.

## Notes

- Filename parsing is tolerant: it collects warnings and unknown tokens instead of failing.
- Default comparison classes are keyed by `family`, `registration_raw`, `division`, `pitch`, and `mic_location`.
- Comparisons are run within those classes, and only across different `organ_id` values.
- `librosa` is required in this project for audio loading and low-level audio processing.
- The listening-dataset CSV groups exported pairs by batch, records which toot index from each source file was used, and appends same-organ control pairs at the end.
