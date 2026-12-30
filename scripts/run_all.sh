#!/usr/bin/env bash
# BD-29: ONE command for everything. Run in Ubuntu from the BD-29 folder:
#
#     bash scripts/run_all.sh
#
# Keep the Ubuntu window OPEN and the laptop PLUGGED IN with sleep disabled.
# Safe to stop (Ctrl+C, power cut) and re-run: every step skips what is already done,
# and the experiment continues from results/trials.jsonl.
#
# Steps: setup -> cluster -> smoke test -> data -> experiment (seed 0 -> RQ3 pilot -> seeds 1-5 -> repeats)
#        analysis is refreshed after every phase -> results/analysis/  and  results_bundle.zip
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"; mkdir -p logs results
LOG="logs/run_all_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
say() { echo; echo "######## $(date '+%F %T')  $*"; }

say "BD-29 run_all starting in $ROOT"
echo "Keep this window open. Laptop: plugged in, sleep = Never, same power mode throughout."

# ---------------------------------------------------------------- 1. setup
if [ ! -f "$HOME/.bd29env" ] || ! "$HOME/bd29-venv/bin/python" -c "import optuna, torch, pyspark, shap" 2>/dev/null; then
  say "1/5 setup (first run only, ~10-15 min)"
  bash scripts/01_setup_env.sh || { echo "SETUP FAILED - see logs/"; exit 1; }
else
  say "1/5 setup already done"
fi
source "$HOME/.bd29env"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}" BD29_ROOT="$ROOT"
PY="$BD29_VENV/bin/python"

# ---------------------------------------------------------------- 2. cluster
say "2/5 cluster"
bash scripts/02_cluster.sh status >/dev/null 2>&1 || bash scripts/02_cluster.sh start || { echo "CLUSTER FAILED"; exit 1; }

# ---------------------------------------------------------------- 3. smoke test
if [ -f results/.smoke_pass ]; then
  say "3/5 smoke test already passed"
else
  say "3/5 smoke test"
  if bash scripts/03_smoke_test.sh; then touch results/.smoke_pass; else echo "SMOKE TEST FAILED - see logs/"; exit 1; fi
fi

# ---------------------------------------------------------------- 4. data
if [ -f "$BD29_DATA/higgs/manifest.json" ] && grep -q '"sizes": true' "$BD29_DATA/higgs/manifest.json"; then
  say "4/5 data already prepared"
else
  say "4/5 data (download 2.6 GB + build splits, ~20-40 min)"
  bash scripts/04_prepare_data.sh || { echo "DATA FAILED - see logs/"; exit 1; }
fi

# ---------------------------------------------------------------- 5. experiment
analyse() {
  "$PY" -m bd29.analysis > logs/analysis_last.log 2>&1 && echo "  analysis refreshed -> results/analysis/" || echo "  (analysis skipped: $(tail -1 logs/analysis_last.log))"
  rm -f results_bundle.zip
  "$PY" - <<'EOF'
import zipfile, pathlib
root = pathlib.Path(".")
with zipfile.ZipFile("results_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in list(root.glob("results/**/*")) + list(root.glob("logs/*.log")) + [root / "environment.lock"]:
        if p.is_file() and p.stat().st_size < 50_000_000:
            z.write(p)
print("  bundle -> results_bundle.zip")
EOF
}

for PHASE in seed0 pilot seeds repeats; do
  say "5/5 experiment phase: $PHASE   (progress: results/progress.json, live log: logs/run_all.progress.log)"
  for ATTEMPT in 1 2 3 4 5; do
    "$PY" -W ignore -m bd29.experiment --phase "$PHASE" && break
    echo "  phase $PHASE crashed (attempt $ATTEMPT); restarting cluster and resuming in 30 s"
    bash scripts/02_cluster.sh restart >/dev/null 2>&1; sleep 30
  done
  analyse
  "$PY" -m bd29.experiment --status
done

say "ALL DONE"
"$PY" -m bd29.experiment --status
echo "results_bundle.zip holds the outputs for the report."
