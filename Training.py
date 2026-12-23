#!/usr/bin/env python3
"""Piper TTS fine-tuning on a rented Colab GPU over an SSH session.

One command trains a voice round end to end:

    python3 Training.py --lang pl

  * builds the input deck from the triplet library ../AAA/Tomek-PL
    (via `train.py init`: wavs/ + metadata.csv + tomek_pl.json),
  * rents a Colab GPU session through google-colab-cli — the same SSH bridge
    TrueHeartStudio's ./colab.sh uses — and uploads the deck + starting ckpt,
  * trains on the VM: the full Training_PL/EN.ipynb logic (bootstrap, VAD shim,
    checkpoint sanitizing, phase presets scaled by the sample count via
    create_phase_configs, background checkpoint sync),
  * downloads ../PIPER/tomek_pl_{n+1}.ckpt and exports
    ../PIPER/tomek_pl_{n+1}.onnx (+ .onnx.json) locally,
  * stops the session (--keep leaves it warm for the next round).

Numbering: the output is always tomek_<lang>_<max n + 1>, whatever the start.
The round starts from --init zero|N|PATH (default: a crashed run's resume
state when one exists, else the generic tomek_<lang>_zero.ckpt). With
--phase all (default) the phases warmup -> alignment -> core_training ->
consolidation -> fine_tuning chain: the first runs on the starting checkpoint,
each next one continues where the previous ended. Sample-count-derived
hyperparameters come from create_phase_configs(); explicit flags override them.

Deliverable semantics: an existing tomek_<lang>_{n+1}.ckpt is never overwritten
— a missing .onnx is just exported, a complete pair is a loud no-op. Runs are
resume-safe: re-run the same command after an interruption (the state lives in
PIPER/tomek_<lang>-latest.ckpt + .state.json). A long phase runs as short
--epoch-chunk calls, so the local mirror is never more than one chunk behind,
and a lost Colab runtime is re-provisioned automatically (--disable-auto-recover
turns that off).

This file is also the remote worker — it uploads itself to the VM:

    Training.py --remote bootstrap        # one-time VM environment setup
    Training.py --remote train ...        # the training round on the VM

Usage (local):
    Training.py --lang pl [--init zero|N|PATH] [--phase all|warmup|...]
                [--max-epochs N] [--batch-size N] [--segment-size N]
                [--learning-rate F] [--learning-rate-d F]
                [--lr-decay F] [--lr-decay-d F] [--shuffle strong|normal|weak|off]
                [--num-workers N] [--precision 16|32] [--sample-rate N]
                [--early-stop PATIENCE] [--ckpt-sync SECS] [--no-ckpt-sync]
                [--epoch-chunk N] [--auto-recover|--disable-auto-recover]
                [--force-resume]
                [--gpu T4|L4|G4|A100|H100] [--keep] [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

# ── Layout & constants ────────────────────────────────────────────────────────

REPO = Path(__file__).resolve().parent
REMOTE_ROOT = "/content/piper-run"          # bundle + workdir on the VM
REMOTE_PIPER = "/content/piper1-gpl"        # piper1-gpl clone on the VM
PHASE_ORDER = ["warmup", "alignment", "core_training", "consolidation", "fine_tuning"]
PHASE_CHOICES = PHASE_ORDER + ["all"]
COLAB_GPUS = ["T4", "L4", "G4", "A100", "H100"]
SHUFFLE_CHOICES = ["strong", "normal", "weak", "off"]

# Resilience defaults: a long phase runs as several short SSH calls so the
# local checkpoint/state stay fresh, and a lost runtime is re-provisioned
# automatically instead of ending the round.
DEFAULT_EPOCH_CHUNK = 10
MAX_RECOVERIES = 3

# Notebook defaults (Training_PL/EN.ipynb cell 2.1) — the phase presets of
# create_phase_configs override most of these per phase; explicit CLI flags
# win over both.
NB_MAX_EPOCHS = 100
NB_BATCH_SIZE = 8
NB_SEGMENT_SIZE = 6144
NB_PRECISION = "16"
NB_NUM_WORKERS = 2
NB_SHUFFLE = "strong"
NB_SAMPLE_RATE = 22050

ESPEAK_VOICE = {"pl": "pl", "en": "en-us"}
SAMPLE_TEXT = {
    "pl": "Cześć, to jest próbka głosu Tomka. Zdanie to służy do porównywania "
          "kolejnych wersji modelu i sprawdzania, czy wymowa pozostaje wyraźna.",
    "en": "Hello, this is a voice sample from Tomek. This sentence is used to "
          "compare successive versions of the model and to check that the "
          "pronunciation stays clear.",
}

# Routine dependency chatter that would otherwise drown the useful lines
# (Lightning/PyTorch deprecation warnings, TensorFlow banner, numexpr info).
NOISE_SUBSTRINGS = (
    "lightning/pytorch/utilities/_pytree.py",
    "isinstance(treespec, LeafSpec)",
    "To enable the following instructions: AVX",
    "rebuild TensorFlow with the appropriate compiler flags",
    "return _VF.stft(",
    "INFO:numexpr.utils:NumExpr defaulting",
)


class Fail(Exception):
    """User-facing error: printed without a traceback."""


class RuntimeLost(Fail):
    """The Colab runtime (or its uploaded workdir) vanished mid-run.

    Raised only when re-attaching cannot work; run_round turns it into an
    automatic re-provision + resume when auto-recovery is enabled.
    """


# state.json is mutated by the training loop and by the checkpoint sync
# thread, so every mutation + write goes through this lock.
_STATE_LOCK = threading.Lock()


# ── Small helpers ─────────────────────────────────────────────────────────────

def shq(s: str) -> str:
    """POSIX shell single-quote."""
    return "'" + str(s).replace("'", "'\\''") + "'"


def run_bash(cmd: str, capture: bool = False) -> tuple[int, str, str]:
    """Run a shell command (pipefail on) — returns (code, stdout, stderr)."""
    # pipefail: a failing producer in a tar|ssh pipeline must fail the step —
    # a silently dropped bundle entry would only surface much later.
    proc = subprocess.run(["bash", "-c", "set -o pipefail; " + cmd],
                          capture_output=capture, text=True)
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def read_json(path: Path) -> dict:
    """A JSON object from `path`, or {} when it is missing/unreadable."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def dataset_fingerprint(metadata_csv: Path) -> dict:
    """Identity of the input deck: sample count + metadata hash."""
    try:
        raw = metadata_csv.read_bytes()
    except OSError:
        return {}
    return {
        "samples": sum(1 for line in raw.decode("utf-8", "replace").splitlines() if line.strip()),
        "metadata_sha256": hashlib.sha256(raw).hexdigest(),
    }


def log_tail(log_path: Path, nbytes: int = 65536) -> str:
    """The last `nbytes` of a log file (empty when unreadable)."""
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - nbytes))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def last_epoch_from_log(log_path: Path) -> tuple[str, int] | None:
    """(phase, 0-based epoch) of the last completed epoch in the trainer log."""
    matches = re.findall(r"\[phase (\w+)\] epoch (\d+)/\d+ · done", log_tail(log_path))
    if not matches:
        return None
    phase, epoch = matches[-1]
    return phase, int(epoch) - 1


def epoch_val_losses(log_path: Path, phase: str) -> list[float]:
    """val_loss values of this phase's completed epochs (oldest first)."""
    vals = []
    for line in log_tail(log_path).splitlines():
        if not re.match(rf"\[phase {re.escape(phase)}\] epoch \d+/\d+ · done", line):
            continue
        m = re.search(r"val_loss ([\d.eE+-]+)", line)
        if m:
            vals.append(float(m.group(1)))
    return vals


def which_sync(cmd: str) -> str | None:
    r = subprocess.run(["sh", "-c", f"command -v {cmd}"], capture_output=True, text=True)
    p = r.stdout.strip()
    return p if r.returncode == 0 and p else None


def ensure_ssh_key() -> None:
    ssh_dir = Path.home() / ".ssh"
    for f in ("id_ed25519.pub", "id_ecdsa.pub"):
        if (ssh_dir / f).exists():
            return
    key = ssh_dir / "id_ed25519"
    print(f"[collab] no SSH key found — generating {key} (ed25519, no passphrase)")
    ssh_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    r = subprocess.run(
        ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(key), "-C", "piper-tools"],
        stdin=None,
    )
    if r.returncode != 0:
        raise Fail("ssh-keygen failed — create an ed25519 key in ~/.ssh/ and re-run")


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def human_size(path: Path) -> str:
    try:
        return human_bytes(float(path.stat().st_size))
    except OSError:
        return "?"


def validate_resume_pair(ckpt: Path, state_path: Path) -> bool:
    """Whether a locally mirrored checkpoint is complete enough to resume from."""
    st = read_json(state_path)
    if not st:
        print(f"[collab] WARNING: {state_path.name} is missing or unreadable")
        return False
    try:
        size = ckpt.stat().st_size
    except OSError:
        return False
    expected = st.get("checkpoint_size")
    if expected is not None:
        try:
            expected = int(expected)
        except (TypeError, ValueError):
            expected = None
    if expected and expected != size:
        print(f"[collab] WARNING: {ckpt.name} is {human_bytes(size)} but the saved "
              f"state expects {human_bytes(expected)} — the checkpoint is incomplete")
        return False
    return True


def fmt_duration(seconds: float) -> str:
    s = int(seconds)
    if s >= 3600:
        return f"{s // 3600}h {(s % 3600) // 60:02d}m {s % 60:02d}s"
    return f"{s // 60}m {s % 60:02d}s"


def is_noise_line(line: str) -> bool:
    return any(token in line for token in NOISE_SUBSTRINGS)


def run_bash_stream(cmd: str) -> int:
    """Run a shell command, streaming stdout+stderr line by line.

    Known dependency noise is dropped and consecutive identical lines are
    collapsed into one line with a repeat count, so polling or a repeated
    log line never floods the terminal/log.
    """
    proc = subprocess.Popen(
        ["bash", "-c", "set -o pipefail; " + cmd],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    last_line: str | None = None
    repeat = 0

    try:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip("\r\n")
            if is_noise_line(line):
                continue
            if line == last_line:
                repeat += 1
                continue
            if last_line is not None:
                if repeat > 1:
                    print(f"{last_line}  (×{repeat})", flush=True)
                else:
                    print(last_line, flush=True)
            last_line = line
            repeat = 1
        if last_line is not None:
            if repeat > 1:
                print(f"{last_line}  (×{repeat})", flush=True)
            else:
                print(last_line, flush=True)
    finally:
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass
    return proc.wait()


# ── Colab SSH plumbing (mirrors TrueHeartStudio's collabSsh/runBash) ─────────

def collab_session_name(lang: str, session: str | None) -> str:
    return session or f"piper-{lang}"


def collab_ssh_argv(colab_abs: str, session: str, gpu: str) -> list[str]:
    """The ssh argument vector of the bridge (no host/remote command)."""
    # --gpu only sizes a runtime this command creates; it is omitted (and the
    # CLI's "ignored" warning silenced) once the session exists.
    proxy = (f"ProxyCommand={shq(colab_abs)} ssh --proxy-mode -s {session}"
             + (f" --gpu {gpu}" if gpu else ""))
    return [
        "ssh",
        "-o", proxy,
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR",
        # A freshly created runtime can take a while to boot sshd (the banner
        # exchange times out first) — give it room before failing the step.
        "-o", "ConnectTimeout=120",
    ]


def collab_ssh(colab_abs: str, session: str, gpu: str, remote: str) -> str:
    """ssh into the Colab session through google-colab-cli's ProxyCommand bridge.

    The bridge auto-creates the runtime on first connect (--gpu sizes it) and
    every invocation carries a fresh proxy token — long jobs run as repeated
    short calls, never one marathon connection.
    """
    return " ".join(shq(x) for x in collab_ssh_argv(colab_abs, session, gpu)
                    + ["root@colab", remote])


def rsync_e_cmd(colab_abs: str, session: str, gpu: str) -> str:
    """The same bridge as an `rsync -e` value. rsync splits that value with its
    own tokenizer (it strips the quoting) — only space-bearing tokens are
    double-quoted here, so the ProxyCommand keeps its own shell quoting for
    the eventual `sh -c` on the ssh side."""
    def q(t: str) -> str:
        return f'"{t}"' if (" " in t or "'" in t or '"' in t) else t
    return " ".join(q(x) for x in collab_ssh_argv(colab_abs, session, gpu))


# ── Local: deck, checkpoints, plan ───────────────────────────────────────────

def lang_dirs(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    """(samples dir, deck dir, piper dir) — derived from --lang by convention."""
    samples = Path(args.samples_dir) if args.samples_dir else (REPO.parent / "AAA" / f"Tomek-{args.lang.upper()}")
    deck = REPO / f"training_{args.lang}"
    piper = Path(args.piper_dir) if args.piper_dir else (REPO.parent / "PIPER")
    return samples.resolve(), deck.resolve(), piper.resolve()


def count_pairs(samples: Path) -> int:
    if not samples.is_dir():
        return 0
    return sum(1 for p in samples.glob("*.wav") if p.with_suffix(".txt").exists())


def build_deck(samples: Path, deck: Path, lang: str, voice: str) -> int:
    """Fresh input deck from the .wav/.txt triplet pairs (train.py init)."""
    n = count_pairs(samples)
    if n == 0:
        raise Fail(f"no .wav + .txt pairs in {samples} — export triplets first "
                   f"(TrueHeartStudio writes them to ../AAA/Tomek-{lang.upper()})")
    print(f"[deck] building input deck from {samples} ({n} pairs) → {deck}")
    if deck.exists():
        shutil.rmtree(deck)
    deck.parent.mkdir(parents=True, exist_ok=True)
    code, out, err = run_bash(
        f"{shq(sys.executable)} {shq(REPO / 'train.py')} init"
        f" --samples-dir {shq(samples)} --out-dir {shq(deck)} --lang {lang}"
        f" --voice-name {shq(voice)}", capture=True)
    if code != 0:
        raise Fail(f"train.py init failed (exit {code}):\n{out}\n{err}")
    csv_lines = (deck / "metadata.csv").read_text(encoding="utf-8").splitlines()
    wav_bytes = sum(p.stat().st_size for p in (deck / "wavs").glob("*.wav"))
    print(f"[deck] {len(csv_lines)} samples, {wav_bytes / 1e6:.1f} MB of audio")
    return len(csv_lines)


def resolve_checkpoints(args: argparse.Namespace, piper: Path, lang: str,
                        resume: tuple[Path, Path] | None) -> tuple[Path | None, Path, Path, int]:
    """(init ckpt or None when resuming, resume ckpt, output ckpt, next n)."""
    voice = f"tomek_{lang}"
    nums = sorted(
        int(m.group(1)) for p in piper.glob(f"{voice}_*.ckpt")
        if (m := re.fullmatch(rf"{re.escape(voice)}_(\d+)\.ckpt", p.name))
    )
    # Round numbers start at 1: _0 is the migrated baseline by convention and
    # the first output is always _1, even in an empty numbering space.
    n = max(nums) if nums else 0
    out_ckpt = piper / f"{voice}_{n + 1}.ckpt"

    if args.init is None:
        if resume is not None:
            return None, resume[0], out_ckpt, n + 1
        init = piper / f"{voice}_zero.ckpt"
    elif args.init == "zero":
        init = piper / f"{voice}_zero.ckpt"
    elif re.fullmatch(r"\d+", args.init):
        init = piper / f"{voice}_{int(args.init)}.ckpt"
    else:
        init = Path(args.init).expanduser().resolve()
    if not init.exists():
        raise Fail(f"starting checkpoint not found: {init}")
    return init, init, out_ckpt, n + 1


def phase_plan(lang: str, n_samples: int, phase: str) -> list[tuple[str, dict]]:
    sys.path.insert(0, str(REPO))
    from create_phase_configs import create_phase_configs
    configs = create_phase_configs(n_samples)
    names = PHASE_ORDER if phase == "all" else [phase]
    return [(name, configs[name]) for name in names]


def override_applied(preset: dict, args: argparse.Namespace) -> dict:
    """Phase preset values, with explicitly given CLI flags winning."""
    out = dict(preset)
    for key, flag in (
        ("MAX_EPOCHS", "max_epochs"), ("BATCH_SIZE", "batch_size"),
        ("LEARNING_RATE", "learning_rate"), ("LEARNING_RATE_D", "learning_rate_d"),
        ("LR_DECAY", "lr_decay"), ("LR_DECAY_D", "lr_decay_d"),
    ):
        v = getattr(args, flag, None)
        if v is not None:
            out[key] = v
    return out


def print_plan(args: argparse.Namespace, samples: Path, deck: Path, piper: Path,
               init: Path | None, resume_ckpt: Path, out_ckpt: Path,
               n_samples: int, session: str) -> None:
    voice = f"tomek_{args.lang}"
    print("\n── training round plan ──────────────────────────────────────────")
    print(f"  language        : {args.lang} (espeak {ESPEAK_VOICE[args.lang]})")
    print(f"  samples         : {samples} — {count_pairs(samples)} pairs")
    print(f"  input deck      : {deck}  ({n_samples} samples)")
    if init is None:
        print(f"  starting ckpt   : RESUME {resume_ckpt.name} (crashed run state)")
    else:
        print(f"  starting ckpt   : {init}  ({human_size(init)})")
    print(f"  output          : {out_ckpt.name}  +  {out_ckpt.with_suffix('.onnx').name}")
    print(f"  session         : {session} (GPU {args.gpu}{', kept' if args.keep else ''})")
    print(f"  phase preset    : {args.phase}"
          + (f"  · early-stop patience {args.early_stop}" if args.early_stop else ""))
    chunk_txt = f"{args.epoch_chunk}-epoch calls" if args.epoch_chunk else "one call per phase"
    print(f"  resilience      : {chunk_txt} · "
          f"auto-recover {'on' if args.auto_recover else 'off'}")
    plan = phase_plan(args.lang, max(n_samples, 1), args.phase)
    total_epochs = sum(override_applied(cfg, args)["MAX_EPOCHS"] for _, cfg in plan)
    for name, cfg in plan:
        c = override_applied(cfg, args)
        print(f"    {name:<15} epochs {c['MAX_EPOCHS']:>4}  batch {c['BATCH_SIZE']:>3}"
              f"  lr {c['LEARNING_RATE']:.1e}  lr_d {c['LEARNING_RATE_D']:.1e}"
              f"  decay {c['LR_DECAY']:.6f}/{c['LR_DECAY_D']:.6f}")
    print(f"    {'total':<15} epochs {total_epochs:>4}  ({len(plan)} phase(s))")
    print("──────────────────────────────────────────────────────────────────\n")


# ── Local: the round ─────────────────────────────────────────────────────────

def stage_bundle(stage: Path, deck: Path, init_ckpt: Path | None,
                 resume: tuple[Path, Path] | None) -> None:
    """Symlink tree for `tar -h` upload (THS pattern: symlinks + dereference)."""
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    os.symlink(REPO / "Training.py", stage / "Training.py")
    os.symlink(REPO / "create_phase_configs.py", stage / "create_phase_configs.py")
    os.symlink(deck, stage / "data")
    if resume is not None:
        os.symlink(resume[0], stage / "init.ckpt")
        os.symlink(resume[1], stage / "state.json")
    elif init_ckpt is not None:
        os.symlink(init_ckpt, stage / "init.ckpt")
    # A broken staging symlink would be silently dropped by tar (its exit code
    # is masked by the upload pipe) and the VM would train without the data —
    # fail loudly before uploading anything.
    code, out, _ = run_bash(f"find {shq(stage)} -xtype l", capture=True)
    if code != 0 or out.strip():
        raise Fail(f"bundle staging produced broken symlink(s) — refusing to upload:\n{out.strip()}")


class Remote:
    """Short ssh calls into the session (fresh proxy token per call)."""

    def __init__(self, colab_abs: str, session: str, gpu: str):
        self.colab_abs, self.session = colab_abs, session
        self.gpu = gpu   # dropped once the runtime exists

    def ssh(self, remote: str) -> str:
        return collab_ssh(self.colab_abs, self.session, self.gpu, remote)

    def sh(self, remote: str, capture: bool = True) -> tuple[int, str, str]:
        return run_bash(self.ssh(remote), capture=capture)

    def session_exists(self) -> bool:
        """Whether the Colab session still exists (read-only — never creates one)."""
        code, out, err = run_bash(
            f"{shq(self.colab_abs)} status -s {shq(self.session)}", capture=True)
        return code == 0 and "not found" not in (out + err).lower()

    def session_hardware(self) -> str:
        """The runtime's hardware label from `colab status` ('' when unknown)."""
        code, out, err = run_bash(
            f"{shq(self.colab_abs)} status -s {shq(self.session)}", capture=True)
        if code != 0:
            return ""
        m = re.search(r"Hardware:\s*([^\s|]+)", out + err, re.IGNORECASE)
        return m.group(1) if m else ""

    def has_bundle(self) -> bool:
        """Whether this runtime still carries the uploaded /content/piper-run."""
        code, _, _ = self.sh(f"test -f {shq(REMOTE_ROOT)}/Training.py")
        return code == 0

    def provision(self) -> None:
        print("[collab] connecting — the first run opens a Google login in your browser ...")
        code, _, _ = self.sh(f"mkdir -p {shq(REMOTE_ROOT)}/out {shq(REMOTE_ROOT)}/work")
        for attempt in (2, 3):
            if code == 0:
                break
            if attempt == 2:
                # A stale session record (runtime killed while idle, e.g. under
                # --keep) surfaces as a dead /colab/ssh endpoint — drop it and
                # provision a fresh runtime.
                print(f"[collab] session {self.session} unreachable (ssh exit {code}) — "
                      "provisioning a fresh runtime ...")
                run_bash(f"{shq(self.colab_abs)} stop -s {shq(self.session)}", capture=True)
            else:
                # A fresh runtime may still be booting sshd — wait it out before
                # declaring the session unreachable.
                print(f"[collab] still unreachable (ssh exit {code}) — "
                      "waiting 45s for the runtime to finish booting ...")
                time.sleep(45)
            code, _, _ = self.sh(f"mkdir -p {shq(REMOTE_ROOT)}/out {shq(REMOTE_ROOT)}/work")
        if code != 0:
            raise Fail(f"cannot reach the Colab session (ssh exit {code})")
        self.gpu = ""   # runtime exists (or always did) — silence "gpu ignored"

    def rsync(self, src: str, dst: str, label: str = "", quiet: bool = False) -> None:
        """Resumable transfer over the bridge (rsync --partial --append-verify).

        The bridge is flaky under load (WebSocket drops mid-stream) — rsync
        resumes exactly where it stopped, skips what is already there and is
        retried here for the connection drops themselves. Symlinks are
        dereferenced (-L): the stage is a symlink tree and the VM needs files.
        """
        base = rsync_e_cmd(self.colab_abs, self.session, self.gpu)
        for attempt in (1, 2, 3):
            t0 = time.time()
            code, out, err = run_bash(
                f"rsync -aL --partial --append-verify --info=stats2 "
                f"-e {shq(base)} {src} {dst}", capture=True)
            if code == 0:
                if quiet:
                    return
                files_m = re.search(r"Number of regular files transferred:\s*([\d,]+)", out)
                bytes_m = re.search(r"Total transferred file size:\s*([\d,]+)", out)
                n_files = int(files_m.group(1).replace(",", "")) if files_m else None
                n_bytes = int(bytes_m.group(1).replace(",", "")) if bytes_m else None
                name = label or src
                if n_bytes:
                    extra = f"{n_files} file(s), {human_bytes(n_bytes)}" if n_files is not None \
                        else human_bytes(n_bytes)
                    print(f"  [transfer] {name} — {extra} in {fmt_duration(time.time() - t0)}")
                elif n_files == 0 or bytes_m is not None:
                    print(f"  [transfer] {name} — up to date")
                else:
                    tail = [l for l in out.splitlines() if l.strip()][-2:]
                    print("\n".join("  " + l for l in tail) if tail else
                          f"  [transfer] {name} — up to date")
                return
            if attempt < 3:
                print(f"[collab] transfer broke (rsync exit {code}) — resuming "
                      f"(attempt {attempt}/3) ...")
                time.sleep(10)
        raise Fail(f"transfer failed (rsync exit {code}) for {label or src}:\n{out}\n{err}")

    def upload(self, stage: Path) -> None:
        print(f"[collab] uploading the bundle → {REMOTE_ROOT} (resumable) ...")
        self.rsync(f"{stage}/", f"root@colab:{REMOTE_ROOT}/", label="bundle upload")

    def download(self, remote_rel: str, local: Path, quiet: bool = False) -> bool:
        """Stream a file out of the VM to `local` (staging + atomic rename)."""
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(dir=str(local.parent), prefix=f".{local.name}."))
        try:
            self.rsync(f"root@colab:{REMOTE_ROOT}/{remote_rel}", f"{tmp_dir}/",
                       label=f"download {remote_rel}", quiet=quiet)
            os.replace(tmp_dir / Path(remote_rel).name, local)
            return True
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def remote_mtime_size(self, remote_rel: str) -> tuple[float, int] | None:
        # A missing session must never be silently re-created just to stat a
        # file: callers treat None as "nothing to sync" and the round decides.
        if not self.session_exists():
            return None
        code, out, _ = self.sh(f"stat -c '%Y %s' {shq(REMOTE_ROOT + '/' + remote_rel)} 2>/dev/null")
        if code != 0 or not out.strip():
            return None
        m, s = out.strip().split()[:2]
        return float(m), int(s)


def remote_train_cmd(args: argparse.Namespace, voice: str, publish: str) -> str:
    """The remote training command (one blocking call per phase — see run_round)."""
    def opt(name: str, v) -> str:
        return f" --{name} {shq(str(v))}" if v is not None else ""

    cmd = (
        f"cd {shq(REMOTE_ROOT)} && python3 -u Training.py --remote train --one-phase"
        f" --voice-name {voice} --data-root data --init-ckpt init.ckpt"
        f" --out-dir out --publish {shq(publish)}"
        f" --phase {args.phase} --espeak-voice {ESPEAK_VOICE[args.lang]}"
        f" --cache-dir /content/piper_cache"
        f" --resume-state out/state.json"
    )
    if args.no_ckpt_sync:
        cmd += " --no-ckpt-sync"
    else:
        cmd += opt("ckpt-sync", args.ckpt_sync)
    cmd += opt("epoch-chunk", args.epoch_chunk)
    if args.force_resume:
        cmd += " --force-resume"
    for flag, v in (
        ("max-epochs", args.max_epochs), ("batch-size", args.batch_size),
        ("segment-size", args.segment_size), ("precision", args.precision),
        ("learning-rate", args.learning_rate), ("learning-rate-d", args.learning_rate_d),
        ("lr-decay", args.lr_decay), ("lr-decay-d", args.lr_decay_d),
        ("shuffle", args.shuffle), ("num-workers", args.num_workers),
        ("sample-rate", args.sample_rate), ("early-stop", args.early_stop),
    ):
        cmd += opt(flag, v)
    return cmd


def export_onnx(ckpt: Path, onnx: Path, lang: str) -> None:
    """Local ONNX export (train.py export — the notebook's documented step)."""
    venv_py = REPO / ".venv" / "bin" / "python"
    py = str(venv_py) if venv_py.exists() else sys.executable
    print(f"[export] {ckpt.name} → {onnx.name} (this can take a minute) ...")
    code, out, err = run_bash(
        f"{shq(py)} {shq(REPO / 'train.py')} export --checkpoint {shq(ckpt)}"
        f" --output {shq(onnx)} --espeak-voice {shq(ESPEAK_VOICE[lang])}", capture=True)
    if code != 0:
        raise Fail(f"ONNX export failed (exit {code}):\n{out}\n{err}")
    print("\n".join("  " + l for l in out.splitlines()[-3:]))


def run_round(args: argparse.Namespace) -> None:
    lang = args.lang
    voice = f"tomek_{lang}"
    samples, deck, piper = lang_dirs(args)
    session = collab_session_name(lang, args.session)

    # ── Deliverable protection: never touch an existing round output ─────────
    resume_pair: tuple[Path, Path] | None = None
    latest_ckpt = piper / f"{voice}-latest.ckpt"
    latest_state = piper / f"{voice}-latest.state.json"
    prev_ckpt = piper / f"{voice}-latest-prev.ckpt"
    prev_state = piper / f"{voice}-latest-prev.state.json"
    if latest_ckpt.exists() and latest_state.exists() and args.init is None:
        if validate_resume_pair(latest_ckpt, latest_state):
            resume_pair = (latest_ckpt, latest_state)
        elif prev_ckpt.exists() and prev_state.exists() and validate_resume_pair(prev_ckpt, prev_state):
            print(f"[collab] falling back to the previous phase checkpoint {prev_ckpt.name}")
            shutil.copy2(prev_ckpt, latest_ckpt)
            shutil.copy2(prev_state, latest_state)
            resume_pair = (latest_ckpt, latest_state)
        else:
            raise Fail(f"the resume checkpoint {latest_ckpt} is incomplete and there is no "
                       f"valid previous copy — delete it or pass --init to start over")
    init_ckpt, resume_ckpt, out_ckpt, out_n = resolve_checkpoints(args, piper, lang, resume_pair)
    out_onnx = out_ckpt.with_suffix(".onnx")

    if out_ckpt.exists() and out_onnx.exists():
        print("\n  ─────────────────────────────────────────────────────────────")
        print(f"  ⏭  Round already complete — nothing to do: {out_ckpt.name} + {out_onnx.name}")
        print("     Nothing was trained and no Colab session was started.")
        print(f"     Next round writes {voice}_{out_n + 1}.ckpt. To re-train, delete {out_ckpt.name}.")
        print("  ─────────────────────────────────────────────────────────────\n")
        return
    if out_ckpt.exists() and not out_onnx.exists():
        print(f"\n  ⟳ {out_ckpt.name} exists — exporting the missing ONNX only\n")
        export_onnx(out_ckpt, out_onnx, lang)
        print(f"\n  ✓ {out_ckpt.name} + {out_onnx.name} complete\n")
        return

    if args.dry_run:
        n_pairs = count_pairs(samples)
        print_plan(args, samples, deck, piper, init_ckpt, resume_ckpt, out_ckpt,
                   max(n_pairs, 1), session)
        print("  [dry-run] nothing was built or sent — remove --dry-run to run for real\n")
        return

    # ── Preconditions ───────────────────────────────────────────────────────
    colab_bin = which_sync("colab")
    if not colab_bin:
        raise Fail("google-colab-cli is not on PATH. Install it with:\n"
                   "    uv tool install google-colab-cli      (or: pipx install google-colab-cli)\n"
                   "  then re-run this command — the first call opens a Google login in your browser.")
    if not which_sync("ssh") or not which_sync("tar"):
        raise Fail("ssh and tar must be on PATH")
    ensure_ssh_key()
    piper.mkdir(parents=True, exist_ok=True)

    # ── Deck → stage → provision → upload → bootstrap → train ───────────────
    n_samples = build_deck(samples, deck, lang, voice)
    plan = phase_plan(lang, max(n_samples, 1), args.phase)
    plan_cfg = {name: override_applied(cfg, args) for name, cfg in plan}
    for name, c in plan_cfg.items():
        print(f"[plan]   {name:<15} epochs {c['MAX_EPOCHS']:>4}  batch {c['BATCH_SIZE']:>3}")
    print(f"[plan]   {'total':<15} epochs {sum(c['MAX_EPOCHS'] for c in plan_cfg.values()):>4}"
          f"  ({len(plan_cfg)} phase(s))")

    chunk = max(0, int(args.epoch_chunk or 0))
    stage = Path(tempfile.mkdtemp(prefix="piper-collab-"))
    remote = Remote(colab_bin, session, args.gpu)
    stop_done = False

    def stop_session() -> None:
        nonlocal stop_done
        if stop_done:
            return
        stop_done = True
        if args.keep:
            print(f"[collab] session {session} kept — stop it with: ./colab.sh stop --lang {lang}")
            return
        run_bash(f"{shq(colab_bin)} stop -s {shq(session)}", capture=True)
        print(f"[collab] session {session} stopped")

    def seed_remote_state() -> None:
        """Copy the uploaded mirror into the worker's state (or clear it)."""
        if (stage / "state.json").exists():
            code, out, err = remote.sh(
                f"mkdir -p {shq(REMOTE_ROOT)}/out && "
                f"cp {shq(REMOTE_ROOT)}/state.json {shq(REMOTE_ROOT)}/out/state.json")
        else:
            code, out, err = remote.sh(f"rm -f {shq(REMOTE_ROOT)}/out/state.json")
        if code != 0:
            raise Fail(f"cannot seed the remote resume state (exit {code}):\n{out}\n{err}")

    def bootstrap() -> None:
        print("[collab] provisioning the VM — first run builds the piper stack (5-10 min) ...")
        code, out, err = remote.sh(f"python3 {shq(REMOTE_ROOT)}/Training.py --remote bootstrap")
        if code != 0:
            raise Fail(f"VM setup failed (exit {code}):\n{out}\n{err}")
        vm_info = [l.strip() for l in out.splitlines()
                   if "Python" in l or "PyTorch" in l or "CUDA" in l or "GPU" in l]
        if vm_info:
            print("[collab] VM ready — " + " · ".join(vm_info))

    def ensure_remote(recovery: bool) -> None:
        """Provision/upload/bootstrap the VM, or reuse a surviving runtime."""
        if recovery and remote.session_exists():
            if remote.has_bundle():
                print("[collab] reusing the existing runtime and uploaded bundle")
                return
            # An empty replacement runtime may have been created without the
            # requested GPU (the retry passes no --gpu once a runtime exists) —
            # drop it so the re-provision below sizes the GPU correctly.
            hw = remote.session_hardware()
            if hw and args.gpu and not hw.upper().startswith(args.gpu.upper()):
                print(f"[collab] the replacement runtime is {hw}, not {args.gpu} — recreating it")
                run_bash(f"{shq(colab_bin)} stop -s {shq(session)}", capture=True)
        if recovery:
            # The runtime is new (or empty): restart from the freshest local
            # mirror so the worker resumes at the last synced chunk.
            if latest_ckpt.exists() and latest_state.exists():
                stage_bundle(stage, deck, None, (latest_ckpt, latest_state))
            else:
                stage_bundle(stage, deck, init_ckpt, None)
            # A replacement runtime must be requested with the wanted GPU
            # (provision() clears this flag once a runtime exists).
            remote.gpu = args.gpu or ""
        remote.provision()
        remote.upload(stage)
        seed_remote_state()
        bootstrap()

    try:
        stage_bundle(stage, deck, init_ckpt, resume_pair)
        ensure_remote(False)

        train_cmd = remote_train_cmd(args, voice, out_ckpt.name)
        print(f"\n[collab] training on the GPU — {args.phase} phase(s), output {out_ckpt.name}")
        if resume_pair is not None:
            st0 = read_json(latest_state)
            extra = (f", {st0.get('phase_epochs_done')}/{st0.get('phase_max_epochs')} epochs"
                     if st0.get("phase_epochs_done") else "")
            print(f"[collab] resuming from {resume_ckpt.name} "
                  f"({st0.get('phase', '?')} phase{extra})")
        if chunk:
            print(f"[collab] resilience: {chunk}-epoch calls · auto-recover "
                  f"{'on' if args.auto_recover else 'off'}")

        # ── Chunked blocking SSH calls ──────────────────────────────────────
        # Each call trains at most --epoch-chunk epochs (the worker's
        # out/state.json tracks the phase and its epochs_done), streams the
        # remote log while it runs, and the checkpoint + state come home
        # between calls as crash insurance. A lost runtime is re-provisioned
        # and the round continues from the local mirror.
        plan_names = [name for name, _ in plan]
        started = time.time()
        calls = 0
        max_calls = ((sum(max(1, -(-int(c["MAX_EPOCHS"]) // chunk)) for c in plan_cfg.values())
                      if chunk else len(plan_names)) + len(plan_names) + 6)
        # A fresh round (explicit --init or no resume pair) must ignore any
        # stale local state mirror from an older run.
        completed = set(read_json(latest_state).get("completed", [])) if resume_pair is not None else set()
        last_phase_seen = ""
        # Recovery budget: consecutive runtime losses without a synced chunk.
        # A chunk that comes home resets it, so a long round can survive more
        # than MAX_RECOVERIES losses in total as long as it keeps progressing.
        recoveries = 0

        def train_loop() -> None:
            nonlocal calls, completed, last_phase_seen, recoveries
            while calls < max_calls:
                st = read_json(latest_state)
                if st:
                    completed = set(st.get("completed", []))
                done_all = set(plan_names) <= completed
                if done_all and remote.remote_mtime_size(f"out/{out_ckpt.name}") is not None:
                    if calls == 0:
                        print("[collab] the round is already finished on the VM — downloading only")
                    return
                next_phase = next((p for p in plan_names if p not in completed), None)
                cur_done = int(st.get("phase_epochs_done") or 0)
                cur_total = int(st.get("phase_max_epochs") or 0)
                if next_phase is not None and next_phase != last_phase_seen:
                    idx = plan_names.index(next_phase) + 1
                    print(f"[collab] ▶ phase {idx}/{len(plan_names)} {next_phase} — "
                          f"{plan_cfg[next_phase]['MAX_EPOCHS']} epochs, "
                          f"batch {plan_cfg[next_phase]['BATCH_SIZE']}")
                    if cur_done and st.get("phase") == next_phase:
                        print(f"[collab]   resuming at {cur_done}/{cur_total or '?'} epochs")
                    last_phase_seen = next_phase
                before = (set(st.get("completed", [])), st.get("phase"),
                          int(st.get("phase_epochs_done") or 0))
                calls += 1
                code = run_phase_call(remote, train_cmd)
                if code != 0:
                    # A vanished runtime can surface as any exit code, not just
                    # SSH 255/42 (handled inside run_phase_call) — only a live
                    # session makes this a real trainer failure.
                    if not remote.session_exists():
                        raise RuntimeLost(f"the Colab runtime '{session}' disappeared during "
                                          f"the phase call (the trainer exited {code})")
                    raise Fail(f"remote training failed (exit {code}) — see the [remote] lines above "
                               f"(full log: {REMOTE_ROOT}/train.log on the VM)")
                if not remote.session_exists():
                    raise RuntimeLost(f"the Colab runtime '{session}' disappeared after the phase call")
                sync_latest(remote, piper, voice)
                st = read_json(latest_state)
                now_completed = set(st.get("completed", []))
                now = (now_completed, st.get("phase"), int(st.get("phase_epochs_done") or 0))
                for p in [p for p in plan_names if p in now_completed and p not in completed]:
                    idx = plan_names.index(p) + 1
                    print(f"[collab] ✓ phase {idx}/{len(plan_names)} {p} complete "
                          f"({sum(1 for x in plan_names if x in now_completed)}/"
                          f"{len(plan_names)}) · {fmt_duration(time.time() - started)} elapsed")
                    # One extra phase-boundary snapshot: if the live mirror is
                    # ever corrupted, the previous completed phase survives.
                    if latest_ckpt.exists() and latest_state.exists():
                        shutil.copy2(latest_ckpt, prev_ckpt)
                        shutil.copy2(latest_state, prev_state)
                # The phase name matters: warmup can end at the same epoch count
                # where the next phase's first chunk ends (e.g. 10/10 → 10/21).
                if now != before:
                    if not (set(plan_names) <= now_completed):
                        print(f"[collab]   {now[1] or '?'} {now[2]}/"
                              f"{int(st.get('phase_max_epochs') or 0) or '?'} epochs · "
                              f"chunk synced → {latest_ckpt.name}")
                elif not (set(plan_names) <= now_completed):
                    raise Fail(f"phase call finished without any progress "
                               f"(completed: {sorted(now_completed)}; current: {now[1]} at "
                               f"{now[2]} epochs) — re-run: ./colab.sh --lang {lang}")
                completed = now_completed
                recoveries = 0   # a synced chunk means the round is progressing
            else:
                remaining = [p for p in plan_names if p not in completed]
                raise Fail(f"the round did not converge — completed: "
                           f"{[p for p in plan_names if p in completed]}; remaining: {remaining} — "
                           f"re-run to resume: ./colab.sh --lang {lang}")

        while True:
            try:
                train_loop()
                break
            except RuntimeLost as e:
                if not args.auto_recover:
                    raise Fail(f"{e} (auto-recovery is disabled)") from None
                if recoveries >= MAX_RECOVERIES:
                    raise Fail(f"{e} (auto-recovery gave up after {MAX_RECOVERIES} attempts "
                               f"without progress)") from None
                recoveries += 1
                print(f"\n[collab] {e}")
                print(f"[collab] auto-recovering ({recoveries}/{MAX_RECOVERIES}) ...")
                # Re-provisioning touches the network (upload/bootstrap) and can
                # fail transiently; the local mirror is intact, so retry instead
                # of ending the whole round on the first hiccup.
                last_err: Fail | None = None
                for attempt in range(1, 4):
                    try:
                        ensure_remote(True)
                        break
                    except Fail as err:
                        last_err = err
                        if attempt < 3:
                            print(f"[collab] recovery attempt {attempt}/3 failed: {err}")
                            print("[collab] retrying in 15s ...")
                            time.sleep(15)
                else:
                    raise Fail(f"auto-recovery failed after 3 attempts: {last_err}") from None

        # ── Finalize: download the published ckpt, export ONNX ──────────────
        remote_name = f"out/{out_ckpt.name}"
        stamp = remote.remote_mtime_size(remote_name)
        if stamp is None:
            raise Fail(f"the run finished but {remote_name} is missing on the VM")
        print(f"[collab] ↓ {out_ckpt.name} ({stamp[1] / 1e6:.0f} MB)")
        remote.download(remote_name, out_ckpt, quiet=True)
        for stale in (latest_ckpt, prev_ckpt):
            if stale.exists():
                stale.unlink()
        latest_state.unlink(missing_ok=True)
        prev_state.unlink(missing_ok=True)
        if latest_ckpt.exists() or prev_ckpt.exists():
            print(f"[collab] removed the stale resume snapshots")
        export_onnx(out_ckpt, out_onnx, lang)

        elapsed = int(time.time() - started)
        print("\n  ══════════════════════════════════════════════════════════════")
        print(f"  ✓ TRAINING ROUND COMPLETE ({fmt_duration(elapsed)})")
        print(f"    {out_ckpt.name}  ({human_size(out_ckpt)})")
        print(f"    {out_onnx.name}  ({human_size(out_onnx)})")
        print(f"    next round: ./colab.sh --lang {lang}   → {voice}_{out_n + 1}.ckpt")
        print("  ══════════════════════════════════════════════════════════════\n")
    finally:
        stop_session()
        shutil.rmtree(stage, ignore_errors=True)


def _needs_download(stamp: tuple[float, int], local: Path) -> bool:
    """True when the remote (mtime, size) differs from the local file."""
    if not local.exists():
        return True
    try:
        st = local.stat()
    except OSError:
        return True
    return st.st_size != stamp[1] or st.st_mtime < stamp[0] - 1


def sync_latest(remote: "Remote", piper: Path, voice: str) -> None:
    """Mirror the VM's running state + checkpoint when they changed."""
    state = remote.remote_mtime_size("out/state.json")
    if state is not None:
        local_state = piper / f"{voice}-latest.state.json"
        if _needs_download(state, local_state):
            remote.download("out/state.json", local_state, quiet=True)
    latest = remote.remote_mtime_size(f"out/{voice}-latest.ckpt")
    if latest is None:
        return
    local = piper / f"{voice}-latest.ckpt"
    if not _needs_download(latest, local):
        return
    print(f"[collab] ↓ {voice}-latest.ckpt ({latest[1] / 1e6:.0f} MB) — phase checkpoint")
    t0 = time.time()
    remote.download(f"out/{voice}-latest.ckpt", local, quiet=True)
    print(f"  ↳ saved in {fmt_duration(time.time() - t0)}")


def phase_guard(remote_root: str, train_cmd: str, retry: bool = False) -> str:
    """Shell guard: attach to the running trainer or start the next chunk.

    On a retry after a broken SSH call, a trainer that finished during the
    outage must be collected (its train.exit is still there), not relaunched:
    restarting would silently train the next chunk in the same driver call and
    skip the local sync at that boundary.
    """
    r = remote_root
    alive = (f"test -f {shq(r)}/train.pid && kill -0 $(cat {shq(r)}/train.pid) 2>/dev/null"
             f" && tr '\\0' ' ' < /proc/$(cat {shq(r)}/train.pid)/cmdline | grep -q 'remote train'")
    launch = (
        f"if {alive}; then\n"
        f"  echo '[collab] attaching to the running trainer'\n"
        f"else\n"
        f"  rm -f {shq(r)}/train.exit {shq(r)}/train.pid {shq(r)}/train.log.pos\n"
        f"  : > {shq(r)}/train.log\n"
        f"  nohup bash -c {shq(f'( {train_cmd} ) > {r}/train.log 2>&1; echo $? > {r}/train.exit')}"
        f" >/dev/null 2>&1 </dev/null &\n"
        f"  echo $! > {shq(r)}/train.pid\n"
        f"fi"
    )
    if not retry:
        return launch
    return (f"if [ -f {shq(r)}/train.exit ]; then\n"
            f"  echo '[collab] the trainer finished while the call was broken'\n"
            f"else\n{launch}\nfi")


def run_phase_call(remote: "Remote", train_cmd: str) -> int:
    """One blocking SSH call: launch (or attach to) the phase trainer, stream its log.

    The colab bridge allows a single SSH session at a time and holds the call
    while the remote process tree runs — so waiting IS this call. The trainer
    runs under nohup and detached: if the connection drops it keeps training,
    and the next call attaches (pid-file check) instead of starting a duplicate.
    The call's exit code is the trainer's.
    """
    r = REMOTE_ROOT
    # Stream only newly appended log lines (never re-print the last line every
    # poll): a line-count offset survives SSH re-attaches across calls.
    waiter = (
        # A replaced runtime has no uploaded workdir: never pretend to attach
        # to it (exit 42 is mapped to RuntimeLost below).
        f"[ -d {shq(r)} ] || {{ echo '[vm] the remote workdir is gone (the runtime was replaced)'; exit 42; }}\n"
        f"LOG={shq(r)}/train.log\n"
        f"POS={shq(r)}/train.log.pos\n"
        f"shown=0\n"
        f"if [ -f \"$POS\" ]; then shown=$(cat \"$POS\" 2>/dev/null || echo 0); fi\n"
        f"emit() {{\n"
        f"  total=$(wc -l < \"$LOG\" 2>/dev/null || echo 0)\n"
        f"  total=$((total + 0))\n"
        f"  if [ \"$total\" -gt \"$shown\" ]; then\n"
        f"    sed -n \"$((shown + 1)),${{total}}p\" \"$LOG\" 2>/dev/null | sed 's/^/[vm] /'\n"
        f"    shown=$total\n"
        f"    echo \"$shown\" > \"$POS\"\n"
        f"  fi\n"
        f"}}\n"
        f"while :; do\n"
        f"  emit\n"
        f"  if [ -f {shq(r)}/train.exit ]; then break; fi\n"
        f"  if [ ! -f {shq(r)}/train.pid ] || ! kill -0 $(cat {shq(r)}/train.pid) 2>/dev/null; then\n"
        f"    emit\n"
        f"    if [ ! -f {shq(r)}/train.exit ]; then\n"
        f"      echo '[vm] trainer exited without a status'; exit 1; fi\n"
        f"    break\n"
        f"  fi\n"
        f"  sleep 3\n"
        f"done\n"
        f"emit\n"
        # Consume the token: its presence must always mean an unread trainer
        # result, never a stale one from the previous chunk (a retry would
        # otherwise return the old exit code and skip the next chunk).
        f"code=$(cat {shq(r)}/train.exit 2>/dev/null || echo 1)\n"
        f"rm -f {shq(r)}/train.exit\n"
        f"exit $code"
    )
    # The bridge occasionally drops long-held calls (Broken pipe) — the
    # trainer keeps running, so re-attach and keep waiting instead of failing.
    # Only the bridge's own failure (ssh exit 255) is retried: any other code
    # is the trainer's verdict and must not restart the phase.
    for attempt in range(1, 4):
        code = run_bash_stream(remote.ssh(f"{phase_guard(r, train_cmd, retry=attempt > 1)}\n{waiter}"))
        if code == 42:
            raise RuntimeLost(f"the Colab runtime '{remote.session}' was replaced "
                              f"mid-call (its uploaded workdir is gone)")
        if code != 255:
            return code
        if not remote.session_exists():
            raise RuntimeLost(f"the Colab runtime '{remote.session}' disappeared mid-call")
        if attempt < 3:
            print(f"[collab] the SSH call broke (exit {code}) — re-attaching "
                  f"(attempt {attempt + 1}/3) ...")
            time.sleep(15)
    return code


# ── Remote worker (runs on the VM — the Training_PL/EN.ipynb port) ───────────

def remote_bootstrap() -> None:
    """Notebook cell 4: build deps + piper1-gpl (editable) + native extensions."""
    def sh(cmd: str, tolerant: bool = False) -> None:
        print(f"[bootstrap] $ {cmd}")
        code, out, err = run_bash(cmd, capture=True)
        tail = (out + err).splitlines()
        if code != 0 and not tolerant:
            # Failures keep the full log — a truncated pip/build error is
            # impossible to diagnose remotely.
            raise Fail(f"bootstrap step failed (exit {code}): {cmd}\n{out}\n{err}")
        for line in tail[-30:]:
            print("  " + line)

    def piper_importable() -> bool:
        code, _, _ = run_bash("python3 -c 'import piper' 2>/dev/null", capture=True)
        return code == 0

    sh("python3 -m pip install --upgrade pip setuptools wheel")
    sh("python3 -m pip install --upgrade scikit-build cmake ninja wheel setuptools")
    sh(f"if [ ! -d {shq(REMOTE_PIPER)} ]; then\n"
       f"  if git ls-remote git@github.com:tkoziara/piper1-gpl.git >/dev/null 2>&1; then\n"
       f"    git clone git@github.com:tkoziara/piper1-gpl.git {shq(REMOTE_PIPER)}\n"
       f"  else\n"
       f"    git clone https://github.com/tkoziara/piper1-gpl.git {shq(REMOTE_PIPER)}\n"
       f"  fi\n"
       f"fi")

    # Editable install (notebook step). On newer Colab images (Python 3.13,
    # setuptools 84) the classic scikit-build wheel may fail to build — fall
    # back to narrower installs; the verification below judges the result and
    # an in-tree PYTHONPATH install is enough for training either way.
    for install_cmd in (
        f"cd {shq(REMOTE_PIPER)} && python3 -m pip install -e '.[train]'",
        f"cd {shq(REMOTE_PIPER)} && python3 -m pip install --no-build-isolation -e '.[train]'",
        f"cd {shq(REMOTE_PIPER)} && python3 -m pip install --no-build-isolation --no-deps -e .",
    ):
        sh(install_cmd, tolerant=True)
        if piper_importable():
            break

    sh(f"cd {shq(REMOTE_PIPER)} && bash ./build_monotonic_align.sh", tolerant=True)
    sh(f"cd {shq(REMOTE_PIPER)} && python3 setup.py build_ext --inplace -v", tolerant=True)
    # onnxruntime: not preinstalled on newer Colab images and required by
    # piper.voice (it used to ride along with the editable install).
    sh("python3 -m pip install --upgrade onnxruntime onnxscript flask openai-whisper soundfile librosa"
       " lightning pytorch-lightning pysilero-vad pathvalidate 'jsonargparse[signatures]'", tolerant=True)

    # Loud verification: a silent piper failure would only surface mid-training.
    # PYTHONPATH covers the in-tree install (the training launcher sets it too).
    piper_src = f"{REMOTE_PIPER}/src"
    code, out, err = run_bash(
        f"PYTHONPATH={shq(piper_src)} python3 - <<'PY'\n"
        "import torch, sys\n"
        "print('Python', sys.version.split()[0])\n"
        "print('PyTorch', torch.__version__)\n"
        "print('CUDA available', torch.cuda.is_available())\n"
        "if torch.cuda.is_available():\n"
        "    print('CUDA device', torch.cuda.get_device_name(0))\n"
        "import piper\n"
        "print('piper from', piper.__file__)\n"
        "from piper.train.__main__ import VitsLightningCLI  # noqa\n"
        "from piper.train.vits import dataset, lightning  # noqa\n"
        "from piper.train.vits.monotonic_align import maximum_path_c  # noqa (native)\n"
        "import piper.phonemize_espeak  # noqa (native espeakbridge)\n"
        "print('piper.train + native extensions import OK')\n"
        "PY", capture=True)
    print(out)
    if code != 0:
        raise Fail(f"piper1-gpl is not usable after bootstrap:\n{out}\n{err}")
    if not piper_importable():
        print("[bootstrap] note: piper is importable via PYTHONPATH only — fine, "
              "the training launcher sets it")


def _get_pl_version() -> str:
    try:
        import lightning.pytorch as _lp
        return getattr(_lp, "__version__", None) or getattr(_lp, "version", None) or "unknown"
    except Exception:
        try:
            import lightning as _l
            return getattr(_l, "__version__", None) or "unknown"
        except Exception:
            return "unknown"


def patch_dataset_vad_shim() -> None:
    """Notebook cell 10: pysilero_vad compatibility shim in piper's dataset.py."""
    dataset_file = Path(REMOTE_PIPER) / "src" / "piper" / "train" / "vits" / "dataset.py"
    if not dataset_file.exists():
        print("WARNING: could not find dataset.py at expected locations; skipping patch")
        return
    text = dataset_file.read_text(encoding="utf-8")
    marker = "# BEGIN ADDED: pysilero_vad compatibility shim"
    if marker in text:
        print("[remote] dataset.py already patched for VAD compatibility")
        return
    import_line = "from pysilero_vad import SileroVoiceActivityDetector"
    if import_line not in text:
        print("WARNING: VAD import line not found; skipping patch")
        return
    shim = f"""
{marker}
# Compatibility shim: ensure SileroVoiceActivityDetector has a `process_array` method
try:
    if not hasattr(SileroVoiceActivityDetector, "process_array"):
        _orig_vad_cls = SileroVoiceActivityDetector
        class SileroVoiceActivityDetector(_orig_vad_cls):
            def process_array(self, chunk):
                try:
                    if hasattr(self, "is_speech"):
                        res = self.is_speech(chunk)
                        return float(res) if not isinstance(res, (list, tuple)) else float(1.0 if len(res) else 0.0)
                    if hasattr(self, "get_speech_timestamps"):
                        res = self.get_speech_timestamps(chunk)
                        return float(1.0 if res else 0.0)
                    if hasattr(self, "get_speech_probabilities"):
                        res = self.get_speech_probabilities(chunk)
                        if isinstance(res, (list, tuple)):
                            return float(res[0]) if res else 0.0
                        return float(res)
                except Exception:
                    pass
                import numpy as _np
                arr = _np.asarray(chunk)
                if arr.size == 0:
                    return 0.0
                energy = float(_np.mean(_np.abs(arr)))
                return min(1.0, energy / 0.01)
except Exception:
    pass
# END ADDED: pysilero_vad compatibility shim
"""
    dataset_file.write_text(text.replace(import_line, import_line + "\n" + shim), encoding="utf-8")
    print(f"[remote] patched dataset.py for VAD compatibility at {dataset_file}")


def find_newest_ckpt(roots: list[Path], exclude: set[str] | None = None,
                     name: str = "*.ckpt") -> Path | None:
    """Notebook cell 12's search: newest checkpoint across the known locations."""
    exclude = exclude or set()
    cands: list[tuple[float, Path]] = []
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob(name):
            if p.name in exclude:
                continue
            try:
                cands.append((p.stat().st_mtime, p.resolve()))
            except OSError:
                pass
    return max(cands)[1] if cands else None


def prune_old_versions(tts_output: Path, keep: int = 2) -> None:
    """Drop old lightning_logs/version_* dirs (each holds ~1.7 GB of ckpts)."""
    logs = tts_output / "lightning_logs"
    if not logs.is_dir():
        return
    versions = sorted(
        (d for d in logs.iterdir() if d.is_dir() and re.fullmatch(r"version_\d+", d.name)),
        key=lambda d: d.stat().st_mtime)
    for d in versions[:-keep] if keep else versions:
        shutil.rmtree(d, ignore_errors=True)


def sanitize_checkpoint(ckpt_path: Path, out: Path, pl_version: str) -> Path:
    """Notebook cell 10: weights-only checkpoint (strip hparams, inject PL version)."""
    import torch
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    ckpt.pop("hyper_parameters", None)
    ckpt.pop("hparams", None)
    minimal = {k: v for k, v in ckpt.items()
               if k in ("state_dict", "optimizer_states", "lr_schedulers", "epoch", "global_step")}
    if not minimal:
        minimal = ckpt
    minimal.setdefault("pytorch-lightning_version", pl_version)
    minimal.setdefault("pytorch_lightning_version", pl_version)
    torch.save(minimal, str(out))
    return out


def write_state(out_dir: Path, state: dict) -> None:
    with _STATE_LOCK:
        _write_state_locked(out_dir, state)


def _write_state_locked(out_dir: Path, state: dict) -> None:
    state["updated"] = time.time()
    fd, tmp = tempfile.mkstemp(dir=str(out_dir), prefix=".state.", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, out_dir / "state.json")


def state_update(out_dir: Path, state: dict, **changes) -> None:
    """Apply changes and persist the shared state atomically (thread-safe)."""
    with _STATE_LOCK:
        state.update(changes)
        _write_state_locked(out_dir, state)


def run_training_phase(phase_name: str, cfg: dict, args: argparse.Namespace,
                       phase_ckpt: Path | None, pl_version: str,
                       state: dict, out_dir: Path,
                       epoch_offset: int = 0, epoch_total: int | None = None) -> None:
    """Notebook cell 10 — sanitize, launch piper.train, stream, sync checkpoints."""
    import torch
    import textwrap

    patch_dataset_vad_shim()

    data_root = Path(args.data_root).resolve()
    config_path = data_root / f"{args.voice_name}.json"
    if not config_path.exists():
        raise Fail(f"missing required config: {config_path}")

    # Environment tweaks to reduce CUDA fragmentation / OOMs (notebook cell 10)
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "max_split_size_mb:128,allocator:default")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    torch.backends.cudnn.benchmark = False

    # Save weights-only checkpoint and inject PL version to avoid migration errors
    use_ckpt: Path | None = None
    tmp_ckpt: Path | None = None
    if phase_ckpt and phase_ckpt.exists():
        print("[remote] loading checkpoint for weights extraction:", phase_ckpt)
        fd, tmp_path = tempfile.mkstemp(suffix=".ckpt", prefix="weights_only_")
        os.close(fd)
        tmp_ckpt = Path(tmp_path)
        sanitize_checkpoint(phase_ckpt, tmp_ckpt, pl_version)
        use_ckpt = tmp_ckpt
        print("[remote] saved weights-only temporary checkpoint:", tmp_ckpt)
    else:
        print("[remote] no checkpoint present (will start fresh)")

    # Hyperparameters: phase preset (create_phase_configs) + explicit overrides
    max_epochs = cfg.get("MAX_EPOCHS")
    batch_size = int(cfg.get("BATCH_SIZE", NB_BATCH_SIZE))
    num_workers = int(args.num_workers if args.num_workers is not None else NB_NUM_WORKERS)
    segment_size = int(args.segment_size if args.segment_size is not None else NB_SEGMENT_SIZE)
    precision = str(args.precision if args.precision is not None else NB_PRECISION)
    shuffle = args.shuffle or NB_SHUFFLE
    sample_rate = int(args.sample_rate if args.sample_rate is not None else NB_SAMPLE_RATE)

    cli_args = [
        "fit",
        "--data.voice_name", args.voice_name,
        "--data.csv_path", str(data_root / "metadata.csv"),
        "--data.audio_dir", str(data_root / "wavs"),
        "--data.cache_dir", str(args.cache_dir or "/content/piper_cache"),
        "--data.batch_size", str(batch_size),
        "--data.num_workers", str(num_workers),
        "--data.shuffle_mode", shuffle,
        "--data.config_path", str(config_path),
        "--data.espeak_voice", args.espeak_voice,
        "--model.sample_rate", str(sample_rate),
        "--model.learning_rate", str(cfg.get("LEARNING_RATE", 2e-4)),
        "--model.learning_rate_d", str(cfg.get("LEARNING_RATE_D", 1e-4)),
        "--model.lr_decay", str(cfg.get("LR_DECAY", 0.999875)),
        "--model.lr_decay_d", str(cfg.get("LR_DECAY_D", 0.9999)),
        "--model.segment_size", str(segment_size),
        "--trainer.precision", precision,
        "--trainer.default_root_dir", str(data_root / "tts_output"),
        "--trainer.enable_progress_bar", "false",
        "--trainer.enable_model_summary", "false",
    ]
    if use_ckpt:
        cli_args += ["--ckpt_path", str(use_ckpt), "--weights_only", "true"]
    if max_epochs is not None:
        cli_args += ["--trainer.max_epochs", str(max_epochs)]
    if torch.cuda.is_available():
        cli_args += ["--trainer.accelerator", "gpu", "--trainer.devices", "1"]
    print("[remote] final CLI args:", cli_args)

    # The launcher replicates piper.train.main() (same class, same defaults) so
    # clean progress callbacks / an EarlyStopping callback can ride along.
    # warnings are silenced at source (dependency deprecations are filtered
    # again locally in run_bash_stream as a second line of defence).
    launcher = textwrap.dedent("""
        import os, sys, time, pathlib, warnings, logging
        warnings.filterwarnings("ignore")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        logging.getLogger("numexpr").setLevel(logging.WARNING)
        import torch
        torch.serialization.add_safe_globals([pathlib.PosixPath])
        logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.deterministic = False
        from lightning.pytorch.callbacks import Callback, ModelCheckpoint
        from piper.train.__main__ import VitsLightningCLI
        from piper.train.vits.dataset import VitsDataModule
        from piper.train.vits.lightning import VitsModel

        class PhaseProgress(Callback):
            def __init__(self, phase, max_epochs, epoch_offset=0, epoch_total=None):
                self.phase = phase
                self.max_epochs = int(max_epochs) if max_epochs else 0
                self.offset = int(epoch_offset or 0)
                self.total = int(epoch_total or max_epochs or 0)
                self.started = time.time()
                self.epoch_t0 = self.started
                self.last_hb = 0.0
                self.g = []
                self.d = []

            def _epoch_label(self, trainer):
                return (f"epoch {self.offset + trainer.current_epoch + 1}/"
                        f"{self.total or '?'}")

            @staticmethod
            def _metric(trainer, key):
                v = trainer.callback_metrics.get(key)
                if v is None:
                    return None
                try:
                    return float(v.detach().cpu()) if hasattr(v, "detach") else float(v)
                except Exception:
                    return None

            def on_train_epoch_start(self, trainer, pl_module):
                self.epoch_t0 = time.time()
                self.last_hb = 0.0
                self.g = []
                self.d = []

            def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
                g = self._metric(trainer, "loss_g")
                d = self._metric(trainer, "loss_d")
                if g is not None: self.g.append(g)
                if d is not None: self.d.append(d)
                now = time.time()
                if now - self.last_hb >= 30:
                    self.last_hb = now
                    total = getattr(trainer, "num_training_batches", 0) or 0
                    done = batch_idx + 1
                    bits = [f"[phase {self.phase}] {self._epoch_label(trainer)}",
                            f"batch {done}/{total}" if total else f"batch {done}"]
                    if g is not None: bits.append(f"loss_g {g:.4f}")
                    if d is not None: bits.append(f"loss_d {d:.4f}")
                    bits.append(f"{time.time() - self.epoch_t0:.0f}s")
                    print(" · ".join(bits), flush=True)

            def on_train_epoch_end(self, trainer, pl_module):
                val = self._metric(trainer, "val_loss")
                g = sum(self.g) / len(self.g) if self.g else self._metric(trainer, "loss_g")
                d = sum(self.d) / len(self.d) if self.d else self._metric(trainer, "loss_d")
                lr = None
                if getattr(trainer, "optimizers", None):
                    try:
                        lr = trainer.optimizers[0].param_groups[0].get("lr")
                    except Exception:
                        pass
                bits = [f"[phase {self.phase}] {self._epoch_label(trainer)}",
                        f"done in {time.time() - self.epoch_t0:.0f}s"]
                if g is not None: bits.append(f"loss_g {g:.4f}")
                if d is not None: bits.append(f"loss_d {d:.4f}")
                if val is not None: bits.append(f"val_loss {val:.4f}")
                if lr is not None: bits.append(f"lr {lr:.2e}")
                print(" · ".join(bits), flush=True)

            def on_fit_end(self, trainer, pl_module):
                print(f"[phase {self.phase}] training loop finished in {time.time() - self.started:.0f}s", flush=True)

        callbacks = [ModelCheckpoint(save_last=True, save_top_k=1),
                     PhaseProgress(__PHASE_NAME__, __MAX_EPOCHS__,
                                   __EPOCH_OFFSET__, __EPOCH_TOTAL__)]
        VitsLightningCLI(VitsModel, VitsDataModule,
                         trainer_defaults={'max_epochs': -1, 'callbacks': callbacks,
                                           'enable_progress_bar': False,
                                           'enable_model_summary': False},
                         args=__CLI_ARGS__)
    """)
    launcher = (launcher
                .replace("__PHASE_NAME__", repr(phase_name))
                .replace("__MAX_EPOCHS__", repr(max_epochs))
                .replace("__EPOCH_OFFSET__", repr(int(epoch_offset)))
                .replace("__EPOCH_TOTAL__", repr(int(epoch_total) if epoch_total else None))
                .replace("__CLI_ARGS__", repr(cli_args)))
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(launcher)
        launcher_path = f.name
    print("[remote] launcher written to", launcher_path)

    # ── Checkpoint sync worker (notebook cell 10): publish a stable snapshot ─
    sync_stop = threading.Event()
    last_synced_mtime = [0.0]
    tmp_ckpt_name = tmp_ckpt.name if tmp_ckpt else None
    sync_stable = out_dir / f"{args.voice_name}-latest.ckpt"
    search_roots = [
        data_root / "tts_output", data_root,
        Path(f"{REMOTE_PIPER}/lightning_logs"), Path(REMOTE_PIPER),
        Path("/tmp"), Path("/content"),
    ]

    def sync_once(label: str = "") -> None:
        src = find_newest_ckpt(search_roots, {tmp_ckpt_name} if tmp_ckpt_name else set(),
                               name="last.ckpt")
        if src is None:
            return
        try:
            mtime = src.stat().st_mtime
        except OSError:
            return
        if mtime <= last_synced_mtime[0]:
            return
        try:
            size1, mtime1 = src.stat().st_size, src.stat().st_mtime
            time.sleep(5)   # still being written?
            size2, mtime2 = src.stat().st_size, src.stat().st_mtime
            if size1 != size2 or mtime1 != mtime2:
                print("[ckpt-sync] checkpoint is still changing, will retry next poll", flush=True)
                return
            size = size2
        except OSError:
            return
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            # Atomic: a death mid-copy must never leave a truncated snapshot
            # under the name the local side resumes from.
            staging = out_dir / f".{sync_stable.name}.part"
            try:
                shutil.copy2(str(src), str(staging))
                os.replace(staging, sync_stable)
            finally:
                staging.unlink(missing_ok=True)
            last_synced_mtime[0] = mtime
            changes = dict(phase=phase_name, checkpoint_mtime=mtime, checkpoint_size=size)
            progress = last_epoch_from_log(Path(REMOTE_ROOT) / "train.log")
            if progress is not None:
                changes.update(checkpoint_phase=progress[0], checkpoint_epoch=progress[1])
            state_update(out_dir, state, **changes)
            tag = f" ({label})" if label else ""
            print(f"[ckpt-sync{tag}] saved → {sync_stable.name}  (source: {src.name})", flush=True)
        except FileNotFoundError:
            print("[ckpt-sync] checkpoint replaced by trainer, will retry next poll", flush=True)
        except Exception as e:   # noqa: BLE001
            print(f"[ckpt-sync] WARNING: copy failed: {e}", flush=True)

    def sync_worker() -> None:
        poll = int(args.ckpt_sync or 300)
        while not sync_stop.wait(timeout=poll):
            sync_once()
        sync_once(label="final")

    sync_thread = threading.Thread(target=sync_worker, daemon=True, name="ckpt-sync")
    if not args.no_ckpt_sync:
        sync_thread.start()
        print(f"[remote] checkpoint sync thread started (poll interval: {args.ckpt_sync or 300} s)")
    else:
        print("[remote] checkpoint sync disabled (--no-ckpt-sync)")

    # ── Launch and stream ───────────────────────────────────────────────────
    python_exe = sys.executable
    cmd = [python_exe, "-u", launcher_path]
    env = os.environ.copy()
    piper_src = Path(REMOTE_PIPER) / "src"
    if piper_src.exists():
        env["PYTHONPATH"] = str(piper_src) + os.pathsep + env.get("PYTHONPATH", "")
    print("[remote] launching training subprocess:", " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1,
                            cwd=str(Path(REMOTE_PIPER) if Path(REMOTE_PIPER).exists() else os.getcwd()),
                            env=env)
    try:
        for line in proc.stdout:
            print(line, end="")
        ret = proc.wait()
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
    print("[remote] subprocess exited with", ret)

    sync_stop.set()
    if sync_thread.is_alive():
        print("[remote] waiting for checkpoint sync thread to finish ...")
        sync_thread.join(timeout=120)

    if tmp_ckpt and tmp_ckpt.exists():
        try:
            tmp_ckpt.unlink()
            print("[remote] removed temporary ckpt", tmp_ckpt)
        except Exception as e:   # noqa: BLE001
            print("WARNING: could not remove temp ckpt:", e)
    try:
        os.remove(launcher_path)
    except OSError:
        pass

    if ret != 0:
        raise Fail(f"training subprocess failed (exit {ret})")


def remote_train(args: argparse.Namespace) -> None:
    """The training round on the VM (notebook cells 2.2 + 10 + 12)."""
    import torch  # noqa: F401  (presence check)
    sys.path.insert(0, str(REPO))
    from create_phase_configs import create_phase_configs

    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_root / "metadata.csv"
    if not csv_path.exists():
        raise Fail(f"missing dataset: {csv_path}")
    fingerprint = dataset_fingerprint(csv_path)
    n_samples = int(fingerprint.get("samples", 0))
    print("[remote] dataset sample count:", n_samples)

    configs = create_phase_configs(n_samples)
    phases = PHASE_ORDER if args.phase == "all" else [args.phase]
    for name in phases:
        if name not in configs:
            raise Fail(f"unknown training phase: {name}")
    resolved = {name: override_applied(configs[name], args) for name in phases}

    state: dict = {
        "version": 2,
        "voice": args.voice_name,
        "publish": args.publish,
        "phases": phases,
        "phase_index": 0,
        "completed": [],
        "phase": phases[0],
        "phase_epochs_done": 0,
        "phase_max_epochs": resolved[phases[0]]["MAX_EPOCHS"],
        "phase_configs": resolved,
        "dataset": fingerprint,
    }
    init_ckpt = Path(args.init_ckpt) if args.init_ckpt else None
    if init_ckpt is not None and not init_ckpt.exists():
        print(f"[remote] init checkpoint {init_ckpt} is not present on this VM")
        init_ckpt = None
    resumed = False
    resume_path = Path(args.resume_state) if args.resume_state else None
    if resume_path is not None and resume_path.exists():
        prev = read_json(resume_path)
        if not prev:
            print("[remote] unreadable resume state — starting the plan fresh")
        same_run = (
            prev.get("voice") == args.voice_name
            and prev.get("phases") == phases
            and prev.get("publish") == args.publish
        )
        if same_run and not prev.get("done"):
            prev_dataset = prev.get("dataset") or {}
            if prev_dataset and fingerprint and prev_dataset != fingerprint \
                    and not args.force_resume:
                raise Fail(
                    "the saved resume state was trained on a different dataset "
                    f"(saved: {prev_dataset.get('samples', '?')} samples, "
                    f"now: {n_samples}) — pass --force-resume to continue anyway, "
                    "or delete the -latest files / use --init to start over")
            state = {**state, **prev}
            state["version"] = 2
            state["completed"] = [p for p in state.get("completed", []) if p in phases]
            state["done"] = False
            state["dataset"] = fingerprint or prev_dataset
            # The plan is pinned when the round starts: later CLI overrides
            # must not silently change the budget of an in-progress phase.
            stored = prev.get("phase_configs") or {}
            merged = {name: stored.get(name, resolved[name]) for name in phases}
            changed = [n for n in phases if n not in state["completed"]
                       and n in stored
                       and stored[n].get("MAX_EPOCHS") != resolved[n].get("MAX_EPOCHS")]
            if changed:
                print(f"[remote] note: keeping the saved budget for {', '.join(changed)} "
                      f"(current flags would change MAX_EPOCHS; pass --init to restart)")
            state["phase_configs"] = merged
            resumed = True
            if set(phases) <= set(state["completed"]):
                print("[remote] resuming — all phases complete; publishing the saved checkpoint")
            else:
                next_phase = next((p for p in phases if p not in state["completed"]), "?")
                print(f"[remote] resuming — completed phases: {state['completed']}, "
                      f"next: {next_phase}")
        elif same_run and prev.get("done"):
            # A finished round's state can only mean the round is being
            # re-trained (the deliverable was deleted) — never skip training.
            print("[remote] resume state is from a finished round — starting the plan fresh")
        else:
            print("[remote] resume state does not match this run — starting the plan fresh")

    pl_version = _get_pl_version()
    write_state(out_dir, state)

    def resume_phase_ckpt() -> Path | None:
        """Checkpoint to continue a resumed plan from.

        Within one VM the saved path points at the previous phase's last.ckpt;
        after a crash (fresh VM) that path is gone, so look for a chained
        checkpoint and finally fall back to the uploaded crash-resume snapshot.
        """
        saved = state.get("last_ckpt")
        if saved:
            p = Path(saved)
            if p.exists():
                print(f"[remote] continuing from saved phase checkpoint: {p}")
                return p
        found = find_newest_ckpt([
            data_root / "tts_output",
            Path(f"{REMOTE_PIPER}/lightning_logs"),
        ], name="last.ckpt")
        if found is not None:
            print(f"[remote] continuing from newest phase checkpoint: {found}")
            return found
        if init_ckpt is not None:
            print(f"[remote] continuing from the uploaded crash-resume mirror: {init_ckpt} "
                  f"({state.get('phase')} at {state.get('phase_epochs_done') or 0}/"
                  f"{state.get('phase_max_epochs') or '?'} epochs)")
        return init_ckpt

    phase_ckpt: Path | None = resume_phase_ckpt() if resumed else init_ckpt
    chunk = max(0, int(args.epoch_chunk or 0))
    cur = next((p for p in phases if p not in state.get("completed", [])), None)
    while cur is not None:
        idx = phases.index(cur)
        cfg = dict(state["phase_configs"].get(cur) or resolved[cur])
        total = int(state.get("phase_max_epochs") or cfg["MAX_EPOCHS"]) \
            if state.get("phase") == cur else int(cfg["MAX_EPOCHS"])
        done = int(state.get("phase_epochs_done") or 0) if state.get("phase") == cur else 0
        ck_phase, ck_epoch = state.get("checkpoint_phase"), state.get("checkpoint_epoch")
        if ck_phase == cur and ck_epoch is not None:
            # the synced snapshot can be ahead of the last chunk bookkeeping
            done = max(done, int(ck_epoch) + 1)
        done = min(max(done, 0), total)
        remaining = total - done
        print(f"\n=== Training phase: {cur} ===")
        print("MAX_EPOCHS =", total, "· BATCH_SIZE =", cfg.get("BATCH_SIZE"),
              "· LEARNING_RATE =", cfg.get("LEARNING_RATE"), "· LEARNING_RATE_D =", cfg.get("LEARNING_RATE_D"),
              "· LR_DECAY =", cfg.get("LR_DECAY"), "· LR_DECAY_D =", cfg.get("LR_DECAY_D"))
        phase_t0 = time.time()
        if remaining <= 0:
            # The phase trained to its budget but the bookkeeping was lost.
            print(f"[remote] {cur} is already complete ({done}/{total})")
        else:
            this_call = min(chunk, remaining) if chunk > 0 else remaining
            print(f"[remote] {cur}: training epochs {done + 1}-{done + this_call} of {total}")
            state_update(out_dir, state, phase=cur, phase_index=idx,
                         phase_epochs_done=done, phase_max_epochs=total)
            run_training_phase(cur, {**cfg, "MAX_EPOCHS": this_call}, args, phase_ckpt,
                               pl_version, state, out_dir,
                               epoch_offset=done, epoch_total=total)
            phase_ckpt = find_newest_ckpt([
                data_root / "tts_output", data_root,
                Path(f"{REMOTE_PIPER}/lightning_logs"), Path(REMOTE_PIPER),
                Path("/tmp"), Path("/content"),
            ], name="last.ckpt")
            if phase_ckpt is None:
                raise Fail(f"phase {cur} produced no checkpoint")
            done += this_call
        finished = done >= total
        changes: dict = dict(phase_epochs_done=done)
        if phase_ckpt is not None:
            changes["last_ckpt"] = str(phase_ckpt)
        if finished:
            changes["completed"] = [*state.get("completed", []), cur]
        state_update(out_dir, state, **changes)
        print(f"[remote] phase {cur} at {done}/{total} epochs"
              + (f" in {fmt_duration(time.time() - phase_t0)}" if remaining > 0 else "")
              + f" — checkpoint: {phase_ckpt}")
        # Early stopping is evaluated at chunk boundaries: the best val_loss
        # and the patience counter live in the state, so they survive chunks.
        if not finished and args.early_stop:
            same_early = state.get("early_phase") == cur
            best = state.get("early_best") if same_early else None
            bad = int(state.get("early_bad") or 0) if same_early else 0
            for val in epoch_val_losses(Path(REMOTE_ROOT) / "train.log", cur):
                if best is None or val < float(best) - 1e-6:
                    best, bad = val, 0
                else:
                    bad += 1
            state_update(out_dir, state, early_phase=cur, early_best=best, early_bad=bad)
            if bad >= args.early_stop:
                print(f"[remote] early stop: val_loss did not improve for {bad} epochs")
                state_update(out_dir, state,
                             completed=[*state.get("completed", []), cur])
        # Each chunk leaves a full ~1.7 GB version dir behind; keep the newest
        # two (the current one and a fallback) so disk use stays bounded.
        prune_old_versions(data_root / "tts_output")
        cur = next((p for p in phases if p not in state.get("completed", [])), None)
        if cur is not None and (chunk > 0 or args.one_phase):
            print(f"[remote] chunk boundary at {done}/{total} epochs — "
                  f"handing control back to the local side")
            return

    # ── Publish the final checkpoint under its round name (notebook cell 12) ─
    # phase_ckpt is the last trained/chained checkpoint (or, when resuming a
    # fully completed plan, the saved snapshot); fall back to the notebook
    # search roots only if it is missing.
    final: Path | None = phase_ckpt if phase_ckpt and phase_ckpt.exists() else None
    if final is None:
        final = find_newest_ckpt([
            data_root / "tts_output", data_root,
            Path(f"{REMOTE_PIPER}/lightning_logs"), Path(REMOTE_PIPER),
            Path("/tmp"), Path("/content"),
        ], exclude={args.publish, f"{args.voice_name}-latest.ckpt", "init.ckpt"}
           | {p.name for p in out_dir.glob("*.ckpt")}, name="*.ckpt")
    if final is None:
        raise Fail("no checkpoint found after training")
    publish = out_dir / args.publish
    print("[remote] publishing:", final, "→", publish)
    staging = out_dir / f".publish.{args.publish}.part"
    shutil.copy2(str(final), str(staging))
    os.replace(staging, publish)
    state_update(out_dir, state, done=True, final=str(final))
    print("[remote] training round finished —", publish)


# ── CLI ──────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="Training.py",
        description="Fine-tune a Piper voice on a rented Colab GPU over SSH "
                    "(the Training_PL/EN.ipynb workflow as one command).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="examples:\n"
               "  Training.py --lang pl                    # the full round → PIPER/tomek_pl_1.ckpt + .onnx\n"
               "  Training.py --lang en --init 3           # continue from tomek_en_3.ckpt → tomek_en_4.ckpt\n"
               "  Training.py --lang pl --phase fine_tuning --max-epochs 30\n"
               "  Training.py --lang pl --dry-run          # show the derived plan, touch nothing\n",
    )
    p.add_argument("--lang", choices=["pl", "en"], help="voice/language — drives every path")
    p.add_argument("--samples-dir", help="triplet pairs (.wav/.txt) — default ../AAA/Tomek-<LANG>")
    p.add_argument("--piper-dir", help="checkpoint home — default ../PIPER")
    p.add_argument("--init", metavar="zero|N|PATH",
                   help="starting checkpoint: 'zero' (generic tomek_<lang>_zero.ckpt), a round "
                        "number N (tomek_<lang>_N.ckpt) or a path — default: resume state if a "
                        "crashed run left one, else zero")
    p.add_argument("--phase", choices=PHASE_CHOICES, default="all",
                   help="training phase preset(s) — 'all' chains warmup→alignment→core_training→"
                        "consolidation→fine_tuning (default: all)")
    p.add_argument("--max-epochs", type=int, help=f"override MAX_EPOCHS (notebook default {NB_MAX_EPOCHS})")
    p.add_argument("--batch-size", type=int, help="override BATCH_SIZE (phase presets scale it)")
    p.add_argument("--segment-size", type=int, help=f"override segment size (default {NB_SEGMENT_SIZE})")
    p.add_argument("--precision", choices=["16", "32"], help=f"trainer precision (default {NB_PRECISION})")
    p.add_argument("--learning-rate", type=float, help="override generator learning rate")
    p.add_argument("--learning-rate-d", type=float, help="override discriminator learning rate")
    p.add_argument("--lr-decay", type=float, help="override generator lr decay")
    p.add_argument("--lr-decay-d", type=float, help="override discriminator lr decay")
    p.add_argument("--shuffle", choices=SHUFFLE_CHOICES, help=f"data shuffle rigor (default {NB_SHUFFLE})")
    p.add_argument("--num-workers", type=int, help=f"DataLoader workers (default {NB_NUM_WORKERS})")
    p.add_argument("--sample-rate", type=int, help=f"model sample rate (default {NB_SAMPLE_RATE})")
    p.add_argument("--early-stop", type=int, metavar="PATIENCE",
                   help="stop a phase after PATIENCE epochs without val_loss improvement "
                        "(evaluated at chunk boundaries)")
    p.add_argument("--ckpt-sync", type=int, metavar="SECS",
                   help="checkpoint sync poll interval on the VM (default 300)")
    p.add_argument("--no-ckpt-sync", action="store_true", help="disable the mid-run checkpoint sync")
    p.add_argument("--epoch-chunk", type=int, default=DEFAULT_EPOCH_CHUNK, metavar="N",
                   help=f"epochs per blocking SSH call (default {DEFAULT_EPOCH_CHUNK}; 0 = whole phase). "
                        "Shorter calls keep the local checkpoint/state fresh and bound crash losses.")
    p.add_argument("--auto-recover", action="store_true", default=True,
                   help="re-provision and continue automatically when the Colab runtime is lost (default)")
    p.add_argument("--disable-auto-recover", action="store_false", dest="auto_recover",
                   help="fail instead of recovering when the Colab runtime is lost")
    p.add_argument("--force-resume", action="store_true",
                   help="resume even when the saved state was trained on a different dataset")
    p.add_argument("--gpu", default="T4", help=f"Colab GPU type ({'|'.join(COLAB_GPUS)}, default T4)")
    p.add_argument("--keep", action="store_true", help="leave the session warm after the run")
    p.add_argument("--session", help="override the Colab session name (default piper-<lang>)")
    p.add_argument("--dry-run", action="store_true", help="print the derived plan and exit")

    # VM-side worker (not a user surface — the local side passes these)
    p.add_argument("--remote", choices=["bootstrap", "train"], help=argparse.SUPPRESS)
    p.add_argument("--voice-name", help=argparse.SUPPRESS)
    p.add_argument("--data-root", help=argparse.SUPPRESS)
    p.add_argument("--init-ckpt", help=argparse.SUPPRESS)
    p.add_argument("--out-dir", help=argparse.SUPPRESS)
    p.add_argument("--publish", help=argparse.SUPPRESS)
    p.add_argument("--espeak-voice", help=argparse.SUPPRESS)
    p.add_argument("--cache-dir", help=argparse.SUPPRESS)
    p.add_argument("--resume-state", help=argparse.SUPPRESS)
    p.add_argument("--one-phase", action="store_true", help=argparse.SUPPRESS)
    return p


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.remote == "bootstrap":
            remote_bootstrap()
        elif args.remote == "train":
            remote_train(args)
        else:
            if not args.lang:
                raise Fail("--lang pl|en is required (it drives every path)")
            if args.gpu.upper() not in COLAB_GPUS:
                raise Fail(f"unknown GPU '{args.gpu}' — supported: {', '.join(COLAB_GPUS)}")
            args.gpu = args.gpu.upper()
            run_round(args)
    except Fail as e:
        print(f"\n✗ {e}\n", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[interrupted] — re-run the same command to resume", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
