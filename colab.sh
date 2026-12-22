#!/usr/bin/env bash
# colab.sh — Piper TTS training round on a rented Colab GPU.
#
# Thin driver around `python3 Training.py` (which ports the Training_PL/EN.ipynb
# workflow and drives the Colab session over SSH via google-colab-cli), plus
# live monitoring helpers for a second terminal (GPU/CPU on the VM, session
# state, compute-unit balance, run log).
#
#   ./colab.sh --lang pl               full round: deck → train → tomek_pl_1.ckpt/.onnx
#   ./colab.sh --lang en --init 3      continue from tomek_en_3.ckpt → tomek_en_4.ckpt
#   ./colab.sh --lang pl --dry-run     show the derived plan, touch nothing
#   ./colab.sh --lang pl --max-epochs 2   quick test round (few epochs)
#   ./colab.sh monitor --lang pl       live view in a second terminal (Ctrl-C to stop)
#   ./colab.sh status --lang pl        one-shot session/GPU/CPU/usage snapshot
#   ./colab.sh stop --lang pl          stop the Colab session (stop burning compute units)
#   ./colab.sh samples --lang pl       synthesize a <stem>.wav listening sample for
#                                      every <stem>.onnx in ../PIPER (same stem as
#                                      the .ckpt/.onnx pair; done after each run too)
#   ./colab.sh export-latest --lang pl export tomek_pl-latest.ckpt (even from a
#                                      failed/interrupted round) → .onnx + test .wav
#
# The run output is tee'd to logs/train-<date>.log; `monitor` tails the newest
# one. Runs are resume-safe: re-run the same command after an interruption.
set -o pipefail

# ── configuration (edit here, or override via environment/--lang) ─────────────
PROJ_LANG="${PROJ_LANG:-pl}"                   # pl|en (named PROJ_LANG: LANG is the system locale)
GPU="${GPU-T4}"                                # T4|L4|G4|A100|H100 (empty = provider default)
LOG_DIR="${LOG_DIR:-logs}"                     # run logs (tailed by `monitor`)
MONITOR_INTERVAL="${MONITOR_INTERVAL:-10}"     # seconds between monitor samples
PIPER_DIR="${PIPER_DIR:-../PIPER}"             # checkpoint home (Training.py's --piper-dir)

# ── pre-parse: --lang / --gpu / --session may appear anywhere ─────────────────
CMD=""                                         # run (default) | monitor | status | stop | logs | samples | export-latest | help
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    run|monitor|status|stop|logs|samples|export-latest|help) [ -n "$CMD" ] && ARGS+=("$1") || CMD="$1"; shift ;;
    --lang)     PROJ_LANG="$2"; shift 2 ;;
    --lang=*)   PROJ_LANG="${1#*=}"; shift ;;
    --gpu)      GPU="$2"; shift 2 ;;
    --gpu=*)    GPU="${1#*=}"; shift ;;
    --session)  SESSION_OPT="$2"; shift 2 ;;
    --session=*) SESSION_OPT="${1#*=}"; shift ;;
    --piper-dir)   PIPER_DIR="$2"; shift 2 ;;
    --piper-dir=*) PIPER_DIR="${1#*=}"; shift ;;
    --)         ARGS+=("$@"); break ;;
    *)          ARGS+=("$1"); shift ;;
  esac
done
set -- ${ARGS[@]+"${ARGS[@]}"}
CMD="${CMD:-run}"

# Session name — mirrors Training.py's collabSessionName() exactly.
SESSION="${SESSION_OPT:-piper-$PROJ_LANG}"
TRAINING="Training.py"
cd "$(dirname "$0")" || exit 2

usage() {
  sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'
  cat <<EOF

Commands:
  run       one full training round on the Colab GPU [default; may be omitted:
            ./colab.sh --lang pl --dry-run == ./colab.sh run --lang pl --dry-run]
  monitor   live loop: GPU/CPU on the VM, session state, CU balance, log tail
  status    one-shot snapshot of the same (no interactive SSH)
  logs      tail -f the newest run log
  samples   synthesize <stem>.wav listening samples next to every <stem>.onnx
            in $PIPER_DIR (same stem as the .ckpt/.onnx pair, e.g.
            tomek_pl_1.ckpt/.onnx → tomek_pl_1.wav); also runs after each
            successful round; missing/stale samples only — safe to re-run
  export-latest
            export $PIPER_DIR/tomek_<lang>-latest.ckpt → .onnx (+ .onnx.json)
            and synthesize a matching .wav sample — works even when the last
            round failed to converge / was interrupted
  stop      stop the Colab session '$SESSION'
  help      this text

Run options (passed to Training.py — see: python3 Training.py --help):
  --lang L        pl|en (default: $PROJ_LANG) — drives the triplet library
                  ../AAA/Tomek-<LANG>, the voice tomek_<lang> and ../PIPER
  --init zero|N|PATH
                  starting checkpoint (default: resume state if a crashed run
                  left one, else tomek_<lang>_zero.ckpt); the output is always
                  ../PIPER/tomek_<lang>_<max n + 1>.{ckpt,onnx} + a matching
                  .wav listening sample
  --phase P       warmup|alignment|core_training|consolidation|fine_tuning|all
                  (default: all — the phases chain with sample-count-scaled
                  hyperparameters from create_phase_configs)
  --max-epochs N  and the other training knobs (--batch-size, --learning-rate,
                  --early-stop PATIENCE, ...) — explicit flags beat the presets
  --epoch-chunk N epochs per blocking SSH call (default 10; 0 = whole phase).
                  Shorter calls keep the local checkpoint/state fresh, so a
                  crash loses at most N epochs.
  --disable-auto-recover
                  fail instead of re-provisioning when the Colab runtime is
                  lost mid-run (auto-recovery is on by default)
  --force-resume  resume even when the saved state was trained on a different
                  dataset
  --gpu X         GPU type (default: $GPU)
  --keep          leave the session warm after the run
  --dry-run       print the derived plan and exit
  -- ...          pass the rest verbatim to Training.py

Configuration: edit the header of this script or override via environment,
e.g.  GPU=L4 ./colab.sh --lang en  (the language is PROJ_LANG — LANG is the
system locale and is not used).
EOF
}

need_colab() {
  command -v colab >/dev/null 2>&1 \
    || die "the 'colab' CLI is not on PATH — install with: uv tool install google-colab-cli"
}

die() { echo "colab.sh: $*" >&2; exit 2; }

latest_log() { ls -t "$LOG_DIR"/train-*.log 2>/dev/null | head -1; }

# One-shot GPU/memory line (empty output = session unreachable).
vm_gpu() {
  colab ssh -s "$SESSION" -- \
    'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader' \
    2>/dev/null | tr -d '\r' | head -1
}

# One-shot CPU line: load average + top process + memory.
vm_cpu() {
  colab ssh -s "$SESSION" -- \
    'cut -d" " -f1-3 /proc/loadavg; ps aux --sort=-%cpu | sed -n "2p" | awk "{print \$3\"% \"\$11\" \"\$12}"; free -m | awk "/Mem:/ {print \$3\"/\"\$2\" MB\"}"' \
    2>/dev/null | tr -d '\r' | awk '{printf "%s%s", (NR>1?" | ":""), $0}'
}

cmd_run() {
  # The colab CLI check lives in Training.py — it is also the --dry-run path.
  mkdir -p "$LOG_DIR"
  local log="$LOG_DIR/train-$(date +%Y%m%d-%H%M%S).log"
  echo "[colab.sh] session: $SESSION · language: $PROJ_LANG · log: $log"
  echo "[colab.sh] monitor this run in a second terminal:  ./colab.sh monitor --lang $PROJ_LANG"
  local dry="" a
  for a in "$@"; do [ "$a" = "--dry-run" ] && dry=1; done
  python3 -u "$TRAINING" --lang "$PROJ_LANG" ${GPU:+--gpu "$GPU"} \
    --piper-dir "$PIPER_DIR" "$@" 2>&1 | tee "$log"
  local rc=${PIPESTATUS[0]}
  if grep -qF 'Round already complete' "$log"; then
    printf '\n────────────────────────────────────────────────────────────────\n'
    printf '  NO-OP: the round output is already complete — nothing was trained\n'
    printf '  and no Colab session was started. Next round writes the next number.\n'
    printf '────────────────────────────────────────────────────────────────\n'
  fi
  # Listening samples for the checkpoint home — same stem as the .ckpt/.onnx
  # pair (tomek_pl_1.ckpt/.onnx → tomek_pl_1.wav). Derived artifacts: a failure
  # here never invalidates the trained round.
  if [ "$rc" -eq 0 ] && [ -z "$dry" ]; then
    cmd_samples \
      || echo "colab.sh: WARNING: sample synthesis failed (the round output is fine) — retry: ./colab.sh samples --lang $PROJ_LANG"
  fi
  # On failure, the last thing printed is how to test whatever checkpoint the
  # failed round did manage to sync home (e.g. after just the warmup phase).
  if [ "$rc" -ne 0 ] && [ -z "$dry" ]; then
    print_failure_guidance
  fi
  exit $rc
}

# Last message after a failed/interrupted round: how to export and try the
# latest synced phase checkpoint even though the full plan did not finish.
print_failure_guidance() {
  local latest="$PIPER_DIR/tomek_${PROJ_LANG}-latest.ckpt"
  local state="$PIPER_DIR/tomek_${PROJ_LANG}-latest.state.json"
  local onnx="$PIPER_DIR/tomek_${PROJ_LANG}-latest.onnx"
  local wav="$PIPER_DIR/tomek_${PROJ_LANG}-latest.wav"
  local py=".venv/bin/python" voice text progress=""
  if [ "$PROJ_LANG" = "en" ]; then
    voice="en-us"; text="$SAMPLE_TEXT_EN"
  else
    voice="pl"; text="$SAMPLE_TEXT_PL"
  fi
  text="${SAMPLE_TEXT:-$text}"
  [ -x "$py" ] || py="python3"
  printf '\n────────────────────────────────────────────────────────────────\n'
  printf '  THE ROUND DID NOT FINISH\n'
  if [ -f "$latest" ]; then
    local size
    size=$(stat -c %s "$latest" 2>/dev/null | numfmt --to=iec 2>/dev/null || echo "?")
    printf '  Latest synced checkpoint: %s (%s)\n' "$latest" "$size"
    if [ -f "$state" ] && command -v python3 >/dev/null 2>&1; then
      progress=$(python3 - "$state" <<'PY' 2>/dev/null || true
import json, sys
try:
    s = json.load(open(sys.argv[1]))
    done = s.get("completed", [])
    phases = s.get("phases", [])
    rem = [p for p in phases if p not in done]
    at = ""
    if s.get("phase_epochs_done"):
        at = (f" (interrupted in {s.get('phase')}: "
              f"{s['phase_epochs_done']}/{s.get('phase_max_epochs', '?')} epochs)")
    print(f"completed: {', '.join(done) if done else 'none'}; "
          f"remaining: {', '.join(rem) if rem else 'none'}{at}")
except Exception:
    pass
PY
)
    fi
    [ -n "$progress" ] && printf '  Recorded progress: %s\n' "$progress"
    printf '  It is NOT a fully converged model, but it is usable for testing export/synthesis.\n\n'
    printf '  Export ONNX manually:\n'
    printf '    %s train.py export --checkpoint %q --output %q --espeak-voice %s\n' \
      "$py" "$latest" "$onnx" "$voice"
    printf '  Shortcut (exports ONNX and synthesizes a test WAV):\n'
    printf '    ./colab.sh export-latest --lang %s\n' "$PROJ_LANG"
    printf '  Synthesize a test WAV manually:\n'
    printf '    %s synth.py --model %q --text "%s" --out-file %q\n' \
      "$py" "$onnx" "$text" "$wav"
    printf '  Resume the full training round:\n'
    printf '    ./colab.sh --lang %s\n' "$PROJ_LANG"
  else
    printf '  No synced phase checkpoint exists yet (%s is missing).\n' "$latest"
    printf '  Resume the full training round:\n'
    printf '    ./colab.sh --lang %s\n' "$PROJ_LANG"
  fi
  printf '────────────────────────────────────────────────────────────────\n'
}

cmd_monitor() {
  need_colab
  echo "[colab.sh] monitoring session '$SESSION' every ${MONITOR_INTERVAL}s — Ctrl-C to stop"
  local i=0
  while :; do
    i=$((i + 1))
    local gpu cpu state cu=""
    gpu=$(vm_gpu)
    state=$(colab status -s "$SESSION" 2>&1 | tr -d '\r' | sed 's/^\[colab\] //' | tail -1)
    if [ -n "$gpu" ]; then
      cpu=$(vm_cpu)
    else
      cpu="(no data)"
    fi
    # CU balance is a heavier API call — refresh every ~6th loop only.
    if [ $((i % 6)) -eq 1 ]; then
      cu=$(colab usage 2>&1 | grep -E 'Current balance|Usage rate' | awk '{printf "%s%s", (NR>1?" · ":""), $0}')
    fi
    printf '\n%s  GPU: %s | CPU: %s\n' "$(date +%H:%M:%S)" \
      "${gpu:-(VM busy or unreachable — a running remote call holds the CLI SSH slot)}" "$cpu"
    printf '  session: %s%s\n' "$state" "${cu:+ · $cu}"
    local log; log=$(latest_log)
    if [ -n "$log" ]; then
      printf '  ── tail %s ──\n' "$log"
      tail -5 "$log" | sed 's/^/  /'
    fi
    sleep "$MONITOR_INTERVAL"
  done
}

cmd_status() {
  need_colab
  echo "── sessions ──"; colab sessions 2>&1 | tail -3
  echo "── session '$SESSION' ──"; colab status -s "$SESSION" 2>&1 | sed 's/^\[colab\] //' | tail -3
  echo "── VM ──"
  local gpu; gpu=$(vm_gpu)
  echo "GPU: ${gpu:-(session unreachable)}"
  [ -n "$gpu" ] && echo "CPU: $(vm_cpu)"
  echo "── account ──"; colab usage 2>&1 | tail -3
}

cmd_logs() {
  local log; log=$(latest_log) || die "no logs in $LOG_DIR yet"
  [ -n "$log" ] || die "no logs in $LOG_DIR yet"
  tail -f "$log"
}

# ── listening samples ────────────────────────────────────────────────────────
# For every <stem>.onnx in the checkpoint home synthesize <stem>.wav — the name
# matches the .ckpt/.onnx pair (tomek_pl_1.ckpt/.onnx → tomek_pl_1.wav). The
# texts below are deliberately FIXED across runs so successive rounds can be
# A/B-compared by ear; override ad hoc with SAMPLE_TEXT=... .
SAMPLE_TEXT_PL="Cześć, to jest próbka głosu Tomka. Zdanie to służy do porównywania kolejnych wersji modelu i sprawdzania, czy wymowa pozostaje wyraźna."
SAMPLE_TEXT_EN="Hello, this is a voice sample from Tomek. This sentence is used to compare successive versions of the model and to check that the pronunciation stays clear."

# A python that can import `piper` (the repo venv first, then the system one).
synth_python() {
  if [ -x .venv/bin/python3 ] && .venv/bin/python3 -c 'import piper' 2>/dev/null; then
    echo ".venv/bin/python3"
  elif python3 -c 'import piper' 2>/dev/null; then
    echo "python3"
  else
    return 1
  fi
}

cmd_samples() {
  local dir="$PIPER_DIR" py text onnx stem wav out made=0 fresh=0
  [ -d "$dir" ] || { echo "colab.sh: no checkpoint home at $dir" >&2; return 2; }
  py=$(synth_python) || {
    echo "colab.sh: no python with the 'piper' package — try: .venv/bin/pip install -e '.[train]'" >&2
    return 2
  }
  if [ "$PROJ_LANG" = "en" ]; then text="$SAMPLE_TEXT_EN"; else text="$SAMPLE_TEXT_PL"; fi
  text="${SAMPLE_TEXT:-$text}"
  for onnx in "$dir"/tomek_*.onnx; do
    [ -e "$onnx" ] || { echo "[samples] no ONNX models in $dir — nothing to synthesize"; return 0; }
    stem="${onnx%.onnx}"; wav="$stem.wav"
    if [ -f "$wav" ] && [ "$wav" -nt "$onnx" ]; then
      fresh=$((fresh + 1))
      continue
    fi
    echo "[samples] synthesizing ${wav##*/} from ${onnx##*/} ..."
    if ! out=$("$py" synth.py --model "$onnx" --text "$text" --out-file "$wav" 2>&1); then
      echo "colab.sh: synthesis failed for ${onnx##*/}:" >&2
      echo "$out" | tail -5 >&2
      return 1
    fi
    echo "[samples] ✓ ${wav##*/}  ($(stat -c %s "$wav" | numfmt --to=iec))"
    made=$((made + 1))
  done
  echo "[samples] $made new, $fresh up to date — in $dir"
}

cmd_export_latest() {
  local latest="$PIPER_DIR/tomek_${PROJ_LANG}-latest.ckpt"
  local onnx="$PIPER_DIR/tomek_${PROJ_LANG}-latest.onnx"
  local wav="$PIPER_DIR/tomek_${PROJ_LANG}-latest.wav"
  local py voice text
  [ -f "$latest" ] || die "no latest checkpoint at $latest — run ./colab.sh --lang $PROJ_LANG first"
  py=$(synth_python) || die "no python with the 'piper' package — try: ./setup_venv.sh"
  if [ "$PROJ_LANG" = "en" ]; then
    voice="en-us"; text="$SAMPLE_TEXT_EN"
  else
    voice="pl"; text="$SAMPLE_TEXT_PL"
  fi
  text="${SAMPLE_TEXT:-$text}"
  echo "[export-latest] ${latest##*/} → ${onnx##*/} (this can take a minute) ..."
  "$py" train.py export --checkpoint "$latest" --output "$onnx" --espeak-voice "$voice" \
    || die "ONNX export failed for $latest"
  echo "[export-latest] synthesizing ${wav##*/} ..."
  "$py" synth.py --model "$onnx" --text "$text" --out-file "$wav" \
    || die "sample synthesis failed (ONNX was still written: $onnx)"
  echo "[export-latest] ✓ $onnx ($(stat -c %s "$onnx" | numfmt --to=iec))"
  echo "[export-latest] ✓ $wav ($(stat -c %s "$wav" | numfmt --to=iec))"
}

cmd_stop() {
  need_colab
  echo "[colab.sh] stopping session '$SESSION' ..."
  colab stop -s "$SESSION" 2>&1 | sed 's/^/[colab] /'
}

case "$CMD" in
  run)     cmd_run "$@" ;;
  monitor) cmd_monitor ;;
  status)  cmd_status ;;
  logs)    cmd_logs ;;
  samples) cmd_samples ;;
  export-latest) cmd_export_latest ;;
  stop)    cmd_stop ;;
  help)    usage ;;
  *)       die "unknown command '$CMD' (see: ./colab.sh help)" ;;
esac
