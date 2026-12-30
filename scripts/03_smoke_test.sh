#!/usr/bin/env bash
# BD-29 Step 1c: prove the cluster gives each trial exactly the resources we ask for.
#     bash scripts/03_smoke_test.sh        (cluster must be running: scripts/02_cluster.sh start)
set -uo pipefail
source "$HOME/.bd29env"
cd "$BD29_ROOT"
mkdir -p logs results
LOG="logs/03_smoke_test_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
export PYTHONPATH="$BD29_ROOT/src:${PYTHONPATH:-}"
FAILS=0

echo "== Part A: resource mapping / validator (no Spark needed) =="
"$BD29_VENV/bin/python" - <<'EOF' || FAILS=$((FAILS+1))
import itertools, numpy as np
from bd29.resources import map_allocation, violations, Allocation, REFERENCE
rng = np.random.default_rng(0)
n, bad, seen = 0, 0, set()
for inst in (1, 2, 3, 4):
    for cf, mf, pl in rng.random((5000, 3)):
        a = map_allocation(inst, cf, mf, 3 + 4 * pl); n += 1
        bad += bool(violations(a)); seen.add((a.instances, a.cores, a.memory_gb))
for cf, mf in itertools.product((0.0, 1.0), repeat=2):   # corners of the box
    for inst in (1, 2, 3, 4):
        bad += bool(violations(map_allocation(inst, cf, mf, 7.0))); n += 1
print(f"  mapped {n} random+corner samples -> infeasible: {bad}; distinct (inst,cores,mem) reachable: {len(seen)}")
assert bad == 0, "mapping produced an infeasible allocation"
assert violations(Allocation(4, 2, 3.0, 16)), "validator should reject 4 x 3 GB"
assert not violations(REFERENCE), "reference allocation must be feasible"
print("  validator rejects 4 x 3 GB:", violations(Allocation(4, 2, 3.0, 16))[0])
print("  [ok] Part A")
EOF

echo "== Part B: real Spark apps on the standalone cluster =="
"$BD29_ROOT/scripts/02_cluster.sh" status || { echo "cluster not running: bash scripts/02_cluster.sh start"; echo "RESULT: FAIL"; exit 1; }
OUT="results/smoke_test.jsonl"; : > "$OUT"
#            inst cores mem_gb parts
for cfg in   "1 8 7.0 16" "2 4 3.5 16" "4 2 1.5 32" "3 2 2.0 24" "1 1 1.0 8"; do
  read -r I C M P <<<"$cfg"
  MEM_MB=$(awk -v m="$M" 'BEGIN{printf "%d", m*1024}')
  LINE=$(timeout 180 "$SPARK_HOME/bin/spark-submit" \
      --conf spark.executor.cores="$C" --conf spark.cores.max=$((I*C)) \
      --conf spark.executor.memory="${MEM_MB}m" --conf spark.default.parallelism="$P" \
      src/bd29/smoke_test.py "$I" 2>>"$LOG.spark" | grep '^SMOKE ' | sed 's/^SMOKE //')
  if [ -z "$LINE" ]; then echo "  [FAIL] ${I}x${C}c ${M}G: no result (see $LOG.spark)"; FAILS=$((FAILS+1)); continue; fi
  echo "{\"asked\":{\"instances\":$I,\"cores\":$C,\"memory_gb\":$M,\"partitions\":$P},\"got\":$LINE}" >> "$OUT"
  "$BD29_VENV/bin/python" -c "
import json,sys; r=json.loads(sys.argv[1]); a,g=r['asked'],r['got']
ok = g['executors']==a['instances'] and g['cores_each']==[a['cores']] and g['job_ok']
print(f\"  [{'ok' if ok else 'FAIL'}] asked {a['instances']}x{a['cores']} cores, {a['memory_gb']} GB -> got {g['executors']} executors, cores {g['cores_each']}, startup {g['register_s']} s, job {g['job_s']} s\")
sys.exit(0 if ok else 1)" "$(tail -1 "$OUT")" || FAILS=$((FAILS+1))
done

echo
echo "Details: $OUT   Log: $LOG"
[ "$FAILS" -eq 0 ] && echo "RESULT: PASS" || { echo "RESULT: FAIL ($FAILS checks failed)"; exit 1; }
