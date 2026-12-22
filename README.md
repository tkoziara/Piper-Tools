# Piper TTS local and Google Colab runners

This repository contains scripts and notebooks for preparing Piper TTS datasets,
training models, exporting them to ONNX, and running synthesis tests.

A common workflow is:
1. prepare or collect data locally with `record_samples.py` and set them up for training with `train.py init`
2. train a model on a rented Colab GPU with `./colab.sh --lang pl|en` (or in the browser via `Training_EN.ipynb` / `Training_PL.ipynb`)
3. the round output lands in `../PIPER/tomek_<lang>_<n+1>.{ckpt,onnx}` — or export a checkpoint by hand with `train.py export`
4. synthesize using `synth.py`

Files in this repository:

- `colab.sh` — driver for one-command training rounds on a Colab GPU (run/monitor/status/stop/logs/samples/export-latest).
- `Training.py` — the training runner: local orchestration over SSH plus the remote worker (the notebook logic as a script).
- `install_system_deps.sh` — install required Debian/Ubuntu system packages.
- `bootstrap.sh` — bootstrap the repo and Python environment; optionally installs system packages, clones `piper1-gpl`, builds native extensions, and installs Python dependencies into a venv.
- `setup_venv.sh` — create and activate the local `.venv`, install Python requirements, and prepare the training/export environment.
- `autoenv.sh` — optional per-directory shell setup: auto-detects `.venv`/`venv` and `environment*.sh`/`environment*.env`, activates on entering the repo and restores everything on exit; one shared implementation works across multiple repos.
- `train.py` — main CLI wrapper for dataset initialization, training, and export.
- `synth.py` — runtime synthesis script for built-in voices or a trained ONNX model.
- `voice_samples.py` — batch-synthesize a phrase with all voice models for given languages, then interactively listen and approve/reject samples; supports playback with animated progress and single-key skip.
- `checkpoint.py` — list and download Hugging Face Piper checkpoints.
- `record_samples.py` — interactive web tool for collecting microphone samples plus transcriptions.
- `generate_samples.py` — generate samples from recorded audio clips.
- `create_phase_configs.py` — helper for dynamically generating training phase settings based on dataset size.
- `sample_en.txt` — English test sentence.
- `sample_pl.txt` — Polish test sentence.
- `Training_EN.ipynb` — Google Colab notebook for English training (browser path, GitHub→Colab + Google Drive).
- `Training_PL.ipynb` — Google Colab notebook for Polish training (browser path, GitHub→Colab + Google Drive).
- `Training.md` — tuning guide for notebook training parameters and phase presets.
- `README.md` — this file.

> **Note:** `python3 train.py init` generates `metadata.csv` with bare audio file names
> (for example `0001.wav`). Do not prefix them with `wavs/`; the training loader
> prepends the audio directory automatically.

## Quick start

Install system dependencies first:

```bash
./install_system_deps.sh
```

Create and activate the Python environment, or use the helper script:

```bash
./setup_venv.sh
```

Or manually:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install piper-tts
```

Optional shell auto-activation (same script works in any repo, auto-detects
`.venv` or `venv` and sources `environment*.sh` / `environment*.env` before
activating the venv, restoring everything on exit):

```bash
source ./autoenv.sh --install     # add hook to ~/.bashrc and activate now
source ./autoenv.sh --status      # show detected venv/env files + state
source ./autoenv.sh --uninstall   # remove hook and restore this shell
```

## Training and export

Use `train.py` for training and export. It can:

- prepare a dataset and download a base checkpoint if needed
- run training

Key flags:

- `--out-dir`, `--voice-name`, `--quality`
- `--epochs` — quick trial mode
- `--batch-size N` — override the default batch size
- `--ckpt /path/to/ckpt` — start from a specific checkpoint

If `--ckpt` is omitted, `train.py` will automatically download a base checkpoint into `~/.piper/checkpoints/<quality>`.

The export step requires `onnxscript`, which `setup_venv.sh` installs. If ONNX
export fails, you can still use the trained checkpoint directly or try a different
PyTorch version.

## Training rounds on a Colab GPU (`colab.sh`)

One command runs a full fine-tuning round on a rented Colab GPU over SSH
(google-colab-cli — the same bridge TrueHeartStudio's `./colab.sh` uses):

```bash
./colab.sh --lang pl                 # deck from ../AAA/Tomek-PL → ../PIPER/tomek_pl_1.{ckpt,onnx}
./colab.sh --lang en --init 3        # continue from tomek_en_3.ckpt → tomek_en_4.ckpt
./colab.sh --lang pl --dry-run       # show the derived plan, touch nothing
./colab.sh --lang pl --max-epochs 2  # quick test round (few epochs)
./colab.sh export-latest --lang pl   # export ../PIPER/tomek_pl-latest.ckpt → .onnx + .wav
                                     # (works even after an interrupted/failed round)
```

What one round does:

1. builds the input deck from the triplet pairs `../AAA/Tomek-<LANG>` (`train.py init`:
   22050 Hz mono `wavs/` + `metadata.csv` + `tomek_<lang>.json`),
2. rents a Colab session (`piper-<lang>`, GPU `--gpu`, default T4), uploads the
   deck + starting checkpoint and builds the piper stack on the VM (first run
   of a session takes ~5-10 min),
3. trains with the full notebook logic: VAD shim, checkpoint sanitizing, phase
   presets scaled by the sample count (`create_phase_configs`) — `--phase all`
   (default) chains warmup → alignment → core_training → consolidation →
   fine_tuning; between phases `../PIPER/tomek_<lang>-latest.ckpt` + its state
   come home as crash insurance (the round re-attaches/resumes on re-run),
4. downloads `../PIPER/tomek_<lang>_<n+1>.ckpt` (n = highest existing round)
   and exports `../PIPER/tomek_<lang>_<n+1>.onnx` locally, then synthesizes a
   matching `../PIPER/tomek_<lang>_<n+1>.wav` listening sample (a fixed
   sentence per language, so successive rounds can be A/B-compared by ear;
   `./colab.sh samples` regenerates missing samples at any time),
5. stops the session (`--keep` leaves it warm).

Semantics, in order:

- **The round output is a protected deliverable** — an existing
  `tomek_<lang>_<n+1>.ckpt` is never overwritten: a missing `.onnx` is just
  exported, a complete pair is a loud no-op. To re-train, delete the `.ckpt`.
- **Resume-safe**: re-run the same command after an interruption — the run
  continues from `tomek_<lang>-latest.ckpt` and the recorded phase.
- **Testable partial checkpoints**: if a round fails or is interrupted, the last
  synced `tomek_<lang>-latest.ckpt` can still be exported and synthesized for
  testing; `./colab.sh` prints those exact commands as its final message, or
  run `./colab.sh export-latest --lang <lang>` directly. A partial checkpoint is
  not a substitute for the fully converged round output.
- **Chunked, self-healing runs**: a phase trains in `--epoch-chunk` calls
  (default 10 epochs) and the checkpoint + state are mirrored home after every
  call, so a crash loses at most one chunk. If the Colab runtime disappears, the
  round re-provisions a replacement and continues from the local mirror
  (`--disable-auto-recover` turns that off). `--force-resume` bypasses the
  dataset-consistency check when resuming deliberately on a changed deck.
- **Start point**: `--init zero|N|PATH` (default `zero` = generic
  `tomek_<lang>_zero.ckpt`), while the output number is always max n + 1.
- **Hyperparameters** come from `create_phase_configs(sample count)` per phase;
  explicit flags (`--max-epochs`, `--batch-size`, `--learning-rate`, ...) win
  over the presets. `--early-stop PATIENCE` stops on a stalled `val_loss`.

Phase progress is streamed as new log lines (no repeated tail polling),
with per-epoch `loss_g`/`loss_d`/`val_loss`/`lr` summaries from the VM.

In a second terminal: `./colab.sh monitor --lang pl` (GPU/CPU on the VM, session
state, compute-unit balance, log tail), `./colab.sh status`, `./colab.sh stop`.
Run logs land in `logs/train-<date>.log`. One-time setup: `uv tool install
google-colab-cli` (the first call opens a Google login in your browser).

`Training.py` is also usable directly (`python3 Training.py --lang pl ...`) and
doubles as the remote worker (`--remote bootstrap|train`) — it uploads itself
to the VM. The notebooks stay available for the GitHub→Colab + Google Drive
path; `colab.sh`/`Training.py` carry the same logic without the browser.

## Basic synthesis

```bash
python3 synth.py
python3 synth.py --voice en_US-lessac-medium --text "hello" --play
python3 synth.py --model rounds/round1/model.onnx --text "check one two" --out-file r1.wav
python3 synth.py --model rounds/round1/model.onnx --text "check one two" --play
python3 synth.py --ckpt /path/to/checkpoint.ckpt --text "check one two" --out-file r1.wav
```

By default the output files are written to the repository root as `out_en.wav`
and `out_pl.wav`.

## Sample collection

Use `record_samples.py` to collect `.wav`/`.txt` pairs in a browser:

```bash
python record_samples.py --lang en samples/en
python record_samples.py --lang pl samples/pl
```

Then open `http://localhost:8765` and record a short clip. You can edit the
recognized sentence before saving. The script writes the pair into the
chosen sample directory.

This requires `flask` and `whisper` in the venv; `setup_venv.sh` installs them.