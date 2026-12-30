#!/usr/bin/env bash
# BD-29 Step 1e: time real trials on THIS laptop and update the compute budget.
#     bash scripts/05_calibrate.sh          (cluster running, data prepared)
# ~25-40 min. Results: results/calibration.jsonl + results/calibration_summary.md
set -uo pipefail
source "$HOME/.bd29env"
cd "$BD29_ROOT"; mkdir -p logs results
LOG="logs/05_calibrate_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
export PYTHONPATH="$BD29_ROOT/src:${PYTHONPATH:-}"
"$BD29_ROOT/scripts/02_cluster.sh" status >/dev/null || { echo "start the cluster first: bash scripts/02_cluster.sh start"; exit 1; }
[ -d "$BD29_DATA/higgs/train_p100" ] || { echo "prepare data first: bash scripts/04_prepare_data.sh"; exit 1; }
OUT="results/calibration.jsonl"; : > "$OUT"; FAILS=0

trial() {  # instances cores mem_gb partitions model fidelity [--heavy]
  local I=$1 C=$2 M=$3 P=$4 MODEL=$5 FID=$6 EXTRA=${7:-}
  local MEM_MB; MEM_MB=$(awk -v m="$M" 'BEGIN{printf "%d", m*1024}')
  local T0; T0=$(date +%s.%N)
  local LINE
  LINE=$(BD29_SUBMIT_TS=$T0 timeout 900 "$SPARK_HOME/bin/spark-submit" \
      --conf spark.executor.cores="$C" --conf spark.cores.max=$((I*C)) --conf spark.executor.instances="$I" \
      --conf spark.executor.memory="${MEM_MB}m" --conf spark.default.parallelism="$P" \
      --conf spark.sql.shuffle.partitions="$P" \
      src/bd29/calibrate.py --model "$MODEL" --fidelity "$FID" --instances "$I" $EXTRA 2>>"$LOG.spark" | grep '^CALIB ' | sed 's/^CALIB //')
  local WALL; WALL=$(awk -v a="$T0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')
  if [ -z "$LINE" ]; then echo "  [FAIL] $MODEL $FID ${I}x${C}c ${M}G $EXTRA (timeout or error, see $LOG.spark)"; FAILS=$((FAILS+1)); return; fi
  echo "${LINE%\}}, \"wall_s\": $WALL}" >> "$OUT"
  echo "  [ok] $(printf '%-4s %-4s %-7s %dx%dc %4sG p=%-3s' "$MODEL" "$FID" "${EXTRA:+heavy}" "$I" "$C" "$M" "$P")  wall=${WALL}s  $(echo "$LINE" | "$BD29_VENV/bin/python" -c 'import json,sys;d=json.load(sys.stdin);print("startup=%ss fit=%ss auc=%s executors=%s/%s" % (d["startup_s"], d["fit_s"], d["val_auc"], d["instances_got"], d["instances_asked"]))')"
}

echo "== A. Default hyperparameters x 5 allocations x 3 models (100% data) =="
for alloc in "1 1 1.0 8" "2 2 2.0 16" "2 4 3.5 16" "4 2 1.5 32" "1 8 7.0 16"; do
  for m in lr rf gbt; do trial $alloc $m p100; done
done
echo "== B. Heavy settings at the reference allocation (search-space upper end) =="
for m in rf gbt; do trial 2 4 3.5 16 $m p100 --heavy; done
echo "== C. Cheap fidelities at the reference allocation (RQ3 cost ratio) =="
for m in rf gbt; do for f in p10 p25; do trial 2 4 3.5 16 $m $f; done; done

echo "== D. Summary + updated budget =="
"$BD29_VENV/bin/python" -m bd29.budget results/calibration.jsonl results/calibration_summary.md
echo "Log: $LOG"
[ "$FAILS" -eq 0 ] && echo "RESULT: PASS" || { echo "RESULT: FAIL ($FAILS trials failed)"; exit 1; }
