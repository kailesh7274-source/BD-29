#!/usr/bin/env bash
# BD-29 Step 1b: single-machine Spark standalone cluster (1 master + 1 worker).
#     bash scripts/02_cluster.sh start|stop|status|restart
# Worker size comes from configs/plan.yaml (8 cores, 8 GB). Scratch goes to ~/bd29-data.
set -euo pipefail
[ -f "$HOME/.bd29env" ] || { echo "Run scripts/01_setup_env.sh first."; exit 1; }
source "$HOME/.bd29env"

WORKER_CORES=8
WORKER_MEM=8g
MASTER_URL="spark://localhost:7077"
UI="http://localhost:8080"

write_conf() {
  mkdir -p "$BD29_DATA"/{spark-tmp,spark-work,spark-events,spark-logs}
  cat > "$SPARK_HOME/conf/spark-env.sh" <<EOF
# written by BD-29 scripts/02_cluster.sh
export JAVA_HOME="$JAVA_HOME"
export SPARK_MASTER_HOST=localhost
export SPARK_LOCAL_IP=127.0.0.1
export SPARK_WORKER_CORES=$WORKER_CORES
export SPARK_WORKER_MEMORY=$WORKER_MEM
export SPARK_DAEMON_MEMORY=512m
export SPARK_LOCAL_DIRS="$BD29_DATA/spark-tmp"
export SPARK_WORKER_DIR="$BD29_DATA/spark-work"
export SPARK_LOG_DIR="$BD29_DATA/spark-logs"
export SPARK_WORKER_OPTS="-Dspark.worker.cleanup.enabled=true -Dspark.worker.cleanup.appDataTtl=3600"
export PYSPARK_PYTHON="$PYSPARK_PYTHON"
EOF
  cat > "$SPARK_HOME/conf/spark-defaults.conf" <<EOF
# written by BD-29 scripts/02_cluster.sh
spark.master                     $MASTER_URL
spark.driver.memory              2g
spark.eventLog.enabled           true
spark.eventLog.dir               file://$BD29_DATA/spark-events
spark.ui.showConsoleProgress     false
spark.sql.adaptive.enabled       false
EOF
}

status() {
  if J=$(curl -fs --noproxy '*' "$UI/json/" 2>/dev/null); then
    echo "$J" | "$BD29_VENV/bin/python" -c '
import json,sys; d=json.load(sys.stdin)
alive=[w for w in d["workers"] if w["state"]=="ALIVE"]
print("master: %s  url: %s  alive workers: %d  cores: %s  memory: %d GB  running apps: %d" % (d["status"], d["url"], len(alive), d["cores"], d["memory"] // 1024, len(d["activeapps"])))
sys.exit(0 if alive else 2)'
  else
    echo "master: not running"; return 1
  fi
}

case "${1:-status}" in
  start)
    write_conf
    "$SPARK_HOME/sbin/start-master.sh" >/dev/null || true   # "already running" is fine
    sleep 4
    "$SPARK_HOME/sbin/start-worker.sh" "$MASTER_URL" >/dev/null || true
    for _ in $(seq 1 20); do status >/dev/null 2>&1 && break; sleep 1; done
    status && echo "RESULT: PASS (web UI: $UI)" || { echo "RESULT: FAIL - see $BD29_DATA/spark-logs"; exit 1; } ;;
  stop)
    "$SPARK_HOME/sbin/stop-worker.sh" >/dev/null 2>&1 || true
    "$SPARK_HOME/sbin/stop-master.sh" >/dev/null 2>&1 || true
    echo "cluster stopped" ;;
  restart) "$0" stop; sleep 2; "$0" start ;;
  status)  status ;;
  *) echo "usage: $0 start|stop|status|restart"; exit 1 ;;
esac
