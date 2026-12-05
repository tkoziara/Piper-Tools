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
PIPER/tomek_<lang>-latest.ckpt + .state.json).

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
                [--gpu T4|L4|G4|A100|H100] [--keep] [--dry-run]
"""

from __future__ import annotations

import argparse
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


class Fail(Exception):
    """User-facing error: printed without a traceback."""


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


def human_size(path: Path) -> str:
    try:
        n = float(path.stat().st_size)
    except OSError:
        return "?"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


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
    plan = phase_plan(args.lang, max(n_samples, 1), args.phase)
    for name, cfg in plan:
        c = override_applied(cfg, args)
        print(f"    {name:<15} epochs {c['MAX_EPOCHS']:>4}  batch {c['BATCH_SIZE']:>3}"
              f"  lr {c['LEARNING_RATE']:.1e}  lr_d {c['LEARNING_RATE_D']:.1e}"
              f"  decay {c['LR_DECAY']:.6f}/{c['LR_DECAY_D']:.6f}")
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

    def rsync(self, src: str, dst: str, label: str = "") -> None:
        """Resumable transfer over the bridge (rsync --partial --append-verify).

        The bridge is flaky under load (WebSocket drops mid-stream) — rsync
        resumes exactly where it stopped, skips what is already there and is
        retried here for the connection drops themselves. Symlinks are
        dereferenced (-L): the stage is a symlink tree and the VM needs files.
        """
        base = rsync_e_cmd(self.colab_abs, self.session, self.gpu)
        for attempt in (1, 2, 3):
            code, out, err = run_bash(
                f"rsync -aL --partial --append-verify -e {shq(base)} {src} {dst}",
                capture=True)
            if code == 0:
                tail = [l for l in out.splitlines() if l.strip()][-2:]
                print("\n".join("  " + l for l in tail) if tail else
                      f"  [transfer] {label or src} — up to date")
                return
            if attempt < 3:
                print(f"[collab] transfer broke (rsync exit {code}) — resuming "
                      f"(attempt {attempt}/3) ...")
                time.sleep(10)
        raise Fail(f"transfer failed (rsync exit {code}) for {label or src}:\n{out}\n{err}")

    def upload(self, stage: Path) -> None:
        print(f"[collab] uploading the bundle → {REMOTE_ROOT} (resumable) ...")
        self.rsync(f"{stage}/", f"root@colab:{REMOTE_ROOT}/", label="bundle upload")

    def download(self, remote_rel: str, local: Path) -> bool:
        """Stream a file out of the VM to `local` (staging + atomic rename)."""
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(dir=str(local.parent), prefix=f".{local.name}."))
        try:
            self.rsync(f"root@colab:{REMOTE_ROOT}/{remote_rel}", f"{tmp_dir}/",
                       label=f"download {remote_rel}")
            os.replace(tmp_dir / Path(remote_rel).name, local)
            return True
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def remote_mtime_size(self, remote_rel: str) -> tuple[float, int] | None:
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
        f" --resume-state state.json"
    )
    if args.no_ckpt_sync:
        cmd += " --no-ckpt-sync"
    else:
        cmd += opt("ckpt-sync", args.ckpt_sync)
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
    if latest_ckpt.exists() and latest_state.exists() and args.init is None:
        resume_pair = (latest_ckpt, latest_state)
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
    for name, cfg in plan:
        c = override_applied(cfg, args)
        print(f"[plan]   {name:<15} epochs {c['MAX_EPOCHS']:>4}  batch {c['BATCH_SIZE']:>3}")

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

    try:
        stage_bundle(stage, deck, init_ckpt, resume_pair)
        remote.provision()
        remote.upload(stage)

        print("[collab] provisioning the VM — first run builds the piper stack (5-10 min) ...")
        code, out, err = remote.sh(f"python3 {shq(REMOTE_ROOT)}/Training.py --remote bootstrap")
        if code != 0:
            raise Fail(f"VM setup failed (exit {code}):\n{out}\n{err}")
        for line in out.splitlines():
            if "Python" in line or "PyTorch" in line or "CUDA" in line or "GPU" in line:
                print("  " + line)

        train_cmd = remote_train_cmd(args, voice, out_ckpt.name)
        print(f"\n[collab] training on the GPU — {args.phase} phase(s), output {out_ckpt.name}")
        if resume_pair is not None:
            print(f"[collab] resuming from {resume_ckpt.name} "
                  f"({json.loads(latest_state.read_text()).get('phase', '?')} phase)")

        # ── One blocking SSH call per phase ─────────────────────────────────
        # Each call trains at most one phase (the worker's state.json tracks
        # the plan), streams the remote log while it runs, and the phase
        # checkpoint comes home between calls as crash insurance. A dropped
        # call never kills the trainer — the next call (or a re-run) attaches.
        plan_names = [name for name, _ in plan]
        started = time.time()
        calls = 0
        for _ in range(len(plan_names) + 2):
            done_all = set(plan_names) <= local_completed(latest_state)
            if done_all and remote.remote_mtime_size(f"out/{out_ckpt.name}") is not None:
                if calls == 0:
                    print("[collab] the round is already finished on the VM — downloading only")
                break
            calls += 1
            code = run_phase_call(remote, train_cmd)
            if code != 0:
                raise Fail(f"remote training failed (exit {code}) — see the [remote] lines above "
                           f"(full log: {REMOTE_ROOT}/train.log on the VM)")
            sync_latest(remote, piper, voice)
        else:
            raise Fail("the round did not converge — re-run to resume")

        # ── Finalize: download the published ckpt, export ONNX ──────────────
        remote_name = f"out/{out_ckpt.name}"
        stamp = remote.remote_mtime_size(remote_name)
        if stamp is None:
            raise Fail(f"the run finished but {remote_name} is missing on the VM")
        print(f"[collab] ↓ {out_ckpt.name} ({stamp[1] / 1e6:.0f} MB)")
        remote.download(remote_name, out_ckpt)
        if latest_ckpt.exists():
            latest_ckpt.unlink()
            latest_state.unlink(missing_ok=True)
            print(f"[collab] removed the stale {latest_ckpt.name} — the round is complete")
        export_onnx(out_ckpt, out_onnx, lang)

        elapsed = int(time.time() - started)
        print("\n  ══════════════════════════════════════════════════════════════")
        print(f"  ✓ TRAINING ROUND COMPLETE ({elapsed // 60} min {elapsed % 60} s)")
        print(f"    {out_ckpt.name}  ({human_size(out_ckpt)})")
        print(f"    {out_onnx.name}  ({human_size(out_onnx)})")
        print(f"    next round: ./colab.sh --lang {lang}   → {voice}_{out_n + 1}.ckpt")
        print("  ══════════════════════════════════════════════════════════════\n")
    finally:
        stop_session()
        shutil.rmtree(stage, ignore_errors=True)


def sync_latest(remote: "Remote", piper: Path, voice: str) -> None:
    """Download the VM's running checkpoint snapshot (state.json + latest.ckpt)."""
    state = remote.remote_mtime_size("out/state.json")
    if state is None:
        return
    remote.download("out/state.json", piper / f"{voice}-latest.state.json")
    latest = remote.remote_mtime_size(f"out/{voice}-latest.ckpt")
    if latest is None:
        return
    local = piper / f"{voice}-latest.ckpt"
    if local.exists() and local.stat().st_mtime >= latest[0]:
        return
    print(f"[collab] ↓ {voice}-latest.ckpt ({latest[1] / 1e6:.0f} MB) — phase checkpoint")
    remote.download(f"out/{voice}-latest.ckpt", local)


def local_completed(state_path: Path) -> set[str]:
    """Phases marked done in the local mirror of the worker's state.json."""
    if not state_path.exists():
        return set()
    try:
        return set(json.loads(state_path.read_text(encoding="utf-8")).get("completed", []))
    except (OSError, ValueError):
        return set()


def run_phase_call(remote: "Remote", train_cmd: str) -> int:
    """One blocking SSH call: launch (or attach to) the phase trainer, stream its log.

    The colab bridge allows a single SSH session at a time and holds the call
    while the remote process tree runs — so waiting IS this call. The trainer
    runs under nohup and detached: if the connection drops it keeps training,
    and the next call attaches (pid-file check) instead of starting a duplicate.
    The call's exit code is the trainer's.
    """
    r = REMOTE_ROOT
    alive = (f"test -f {shq(r)}/train.pid && kill -0 $(cat {shq(r)}/train.pid) 2>/dev/null"
             f" && tr '\\0' ' ' < /proc/$(cat {shq(r)}/train.pid)/cmdline | grep -q 'remote train'")
    guard = (
        f"if {alive}; then\n"
        f"  echo '[collab] attaching to the running trainer'\n"
        f"else\n"
        f"  rm -f {shq(r)}/train.exit {shq(r)}/train.pid\n"
        f"  nohup bash -c {shq(f'{train_cmd} > {r}/train.log 2>&1; echo $? > {r}/train.exit')}"
        f" >/dev/null 2>&1 </dev/null &\n"
        f"  echo $! > {shq(r)}/train.pid\n"
        f"fi"
    )
    waiter = (
        f"sleep 2\n"
        f"while [ ! -f {shq(r)}/train.exit ]; do\n"
        f"  if ! kill -0 $(cat {shq(r)}/train.pid) 2>/dev/null; then\n"
        f"    if [ ! -f {shq(r)}/train.exit ]; then\n"
        f"      echo '[vm] trainer exited without a status'; exit 1; fi\n"
        f"    break; fi\n"
        f"  tail -n 1 {shq(r)}/train.log 2>/dev/null | sed 's/^/[vm] /'\n"
        f"  sleep 30\n"
        f"done\n"
        f"exit $(cat {shq(r)}/train.exit)"
    )
    # The bridge occasionally drops long-held calls (Broken pipe) — the
    # trainer keeps running, so re-attach and keep waiting instead of failing.
    # Only the bridge's own failure (ssh exit 255) is retried: any other code
    # is the trainer's verdict and must not restart the phase.
    for attempt in range(1, 4):
        code, _, _ = remote.sh(f"{guard}\n{waiter}", capture=False)
        if code != 255:
            return code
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
    state["updated"] = time.time()
    fd, tmp = tempfile.mkstemp(dir=str(out_dir), prefix=".state.", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, out_dir / "state.json")


def run_training_phase(phase_name: str, cfg: dict, args: argparse.Namespace,
                       phase_ckpt: Path | None, pl_version: str,
                       state: dict, out_dir: Path) -> None:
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
    ]
    if use_ckpt:
        cli_args += ["--ckpt_path", str(use_ckpt), "--weights_only", "true"]
    if max_epochs is not None:
        cli_args += ["--trainer.max_epochs", str(max_epochs)]
    if torch.cuda.is_available():
        cli_args += ["--trainer.accelerator", "gpu", "--trainer.devices", "1"]
    print("[remote] final CLI args:", cli_args)

    # The launcher replicates piper.train.main() (same class, same defaults) so
    # an EarlyStopping callback can ride along — without --early-stop this is
    # exactly the notebook's runpy path.
    launcher = textwrap.dedent(f"""
        import sys, pathlib, torch, logging
        torch.serialization.add_safe_globals([pathlib.PosixPath])
        logging.basicConfig(level=logging.INFO)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.deterministic = False
        from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
        from piper.train.__main__ import VitsLightningCLI
        from piper.train.vits.dataset import VitsDataModule
        from piper.train.vits.lightning import VitsModel
        callbacks = [ModelCheckpoint(save_last=True, save_top_k=1)]
        early_stop = {args.early_stop!r}
        if early_stop:
            callbacks.append(EarlyStopping(monitor='val_loss', patience=int(early_stop), mode='min'))
        VitsLightningCLI(VitsModel, VitsDataModule,
                         trainer_defaults={{'max_epochs': -1, 'callbacks': callbacks}},
                         args={cli_args!r})
    """)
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
        except OSError:
            return
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            staging = Path("/tmp") / f"_ckpt_sync_staging_{args.voice_name}.ckpt"
            try:
                shutil.copy2(str(src), str(staging))
                shutil.copy2(str(staging), str(sync_stable))
            finally:
                staging.unlink(missing_ok=True)
            last_synced_mtime[0] = mtime
            state.update(phase=phase_name, checkpoint_mtime=mtime)
            write_state(out_dir, state)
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
    n_samples = sum(1 for line in csv_path.read_text(encoding="utf-8").splitlines() if line.strip())
    print("[remote] dataset sample count:", n_samples)

    configs = create_phase_configs(n_samples)
    phases = PHASE_ORDER if args.phase == "all" else [args.phase]
    for name in phases:
        if name not in configs:
            raise Fail(f"unknown training phase: {name}")

    state: dict = {
        "version": 1,
        "voice": args.voice_name,
        "publish": args.publish,
        "phases": phases,
        "phase_index": 0,
        "completed": [],
        "phase": phases[0],
    }
    init_ckpt = Path(args.init_ckpt) if args.init_ckpt else None
    if args.resume_state and Path(args.resume_state).exists():
        prev = json.loads(Path(args.resume_state).read_text(encoding="utf-8"))
        prev_done = bool(prev.get("done")) or set(prev.get("completed", [])) >= set(phases)
        if (prev.get("voice") == args.voice_name and prev.get("phases") == phases
                and prev.get("publish") == args.publish and not prev_done):
            state = prev
            print(f"[remote] resuming — completed phases: {prev.get('completed')}, "
                  f"at: {prev.get('phase')}")
        elif prev_done and prev.get("publish") == args.publish:
            # A finished round's state can only mean the round is being
            # re-trained (the deliverable was deleted) — never skip training.
            print("[remote] resume state is from a finished round — starting the plan fresh")
        else:
            print("[remote] resume state does not match this run — starting the plan fresh")

    pl_version = _get_pl_version()
    write_state(out_dir, state)
    phase_ckpt: Path | None = init_ckpt
    for idx, phase_name in enumerate(phases):
        if phase_name in state.get("completed", []):
            print(f"\n=== Skipping completed phase: {phase_name} ===")
            continue
        cfg = override_applied(configs[phase_name], args)
        print(f"\n=== Starting training phase: {phase_name} ===")
        print("MAX_EPOCHS =", cfg.get("MAX_EPOCHS"), "· BATCH_SIZE =", cfg.get("BATCH_SIZE"),
              "· LEARNING_RATE =", cfg.get("LEARNING_RATE"), "· LEARNING_RATE_D =", cfg.get("LEARNING_RATE_D"),
              "· LR_DECAY =", cfg.get("LR_DECAY"), "· LR_DECAY_D =", cfg.get("LR_DECAY_D"))
        state.update(phase=phase_name, phase_index=idx)
        write_state(out_dir, state)
        run_training_phase(phase_name, cfg, args, phase_ckpt, pl_version, state, out_dir)

        # Phase chaining: the next phase continues from this phase's newest
        # checkpoint (the notebook chained through the Drive 'latest' copy).
        phase_ckpt = find_newest_ckpt([
            data_root / "tts_output", data_root,
            Path(f"{REMOTE_PIPER}/lightning_logs"), Path(REMOTE_PIPER),
            Path("/tmp"), Path("/content"),
        ], name="last.ckpt")
        if phase_ckpt is None:
            raise Fail(f"phase {phase_name} produced no checkpoint")
        state.setdefault("completed", []).append(phase_name)
        write_state(out_dir, state)
        if args.one_phase and not set(phases) <= set(state.get("completed", [])):
            print(f"[remote] --one-phase: {phase_name} done — handing control back")
            return

    # ── Publish the final checkpoint under its round name (notebook cell 12) ─
    # The scan covers the notebook's search roots; our own published copies and
    # the uploaded init checkpoint are excluded so a stale round can never win.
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
    state.update(done=True, final=str(final))
    write_state(out_dir, state)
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
                   help="stop after PATIENCE epochs without val_loss improvement (default: off)")
    p.add_argument("--ckpt-sync", type=int, metavar="SECS",
                   help="checkpoint sync poll interval on the VM (default 300)")
    p.add_argument("--no-ckpt-sync", action="store_true", help="disable the mid-run checkpoint sync")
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
