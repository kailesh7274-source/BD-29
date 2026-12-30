#!/usr/bin/env bash
# BD-29 Step 1a: environment check + install. Run in Ubuntu (WSL2) from the BD-29 folder:
#     bash scripts/01_setup_env.sh
# Safe to re-run: finished parts are detected and skipped.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${BD29_DATA:-$HOME/bd29-data}"
OPT="$HOME/opt"
VENV="$HOME/bd29-venv"
mkdir -p "$ROOT/logs" "$DATA/downloads" "$OPT"
LOG="$ROOT/logs/01_setup_env_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

ok()   { echo "  [ok]   $*"; }
warn() { echo "  [warn] $*"; WARNINGS=$((WARNINGS+1)); }
die()  { echo "  [FAIL] $*"; echo "RESULT: FAIL"; exit 1; }
WARNINGS=0

echo "== BD-29 environment setup  $(date '+%F %T %Z') =="

# ---------------------------------------------------------------- 1. machine
echo "-- 1. Machine"
grep -qi microsoft /proc/version && ok "running inside WSL" || warn "not WSL; fine if this is native Linux"
CORES=$(nproc); MEM_GB=$(free -g | awk '/^Mem:/{print $2}'); DISK_GB=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)
echo "  cores=$CORES  ram_total=${MEM_GB}G  free_disk_home=${DISK_GB}G"
[ "$CORES" -ge 9 ] && ok "enough cores for an 8-core worker + driver" || warn "only $CORES cores visible; .wslconfig processors=10 recommended"
[ "$DISK_GB" -ge 15 ] && ok "disk ok" || die "need >= 15 GB free in \$HOME (HIGGS 2.6 GB + Spark + scratch)"
if [ "$MEM_GB" -lt 11 ]; then
  warn "WSL sees only ${MEM_GB} GB RAM. The plan needs ~12 GB (8 GB worker + 2 GB driver + daemons)."
  WINUSER=$(cmd.exe /c "echo %USERNAME%" 2>/dev/null | tr -d '\r' || true)
  WSLCFG="/mnt/c/Users/${WINUSER}/.wslconfig"
  if [ -n "$WINUSER" ] && [ ! -e "$WSLCFG" ]; then
    printf '[wsl2]\nmemory=12GB\nprocessors=10\n' > "$WSLCFG"
    echo "  -> created $WSLCFG (memory=12GB, processors=10)."
  elif [ -e "$WSLCFG" ]; then
    echo "  -> $WSLCFG already exists; make sure its [wsl2] section has: memory=12GB and processors=10"
  fi
  echo "  -> In PowerShell run:  wsl --shutdown   then reopen Ubuntu and re-run this script."
  die "restart WSL to apply the memory limit"
fi
ok "RAM ok for the plan"

# ---------------------------------------------------------------- 2. system packages
echo "-- 2. Java + Python"
need_apt=()
JAVA_MAJOR=$(java -version 2>&1 | awk -F'"' '/version/{split($2,a,".");print a[1]}' || true)
if [[ "$JAVA_MAJOR" == "17" || "$JAVA_MAJOR" == "21" ]]; then ok "Java $JAVA_MAJOR"; else need_apt+=(openjdk-17-jdk-headless); fi
python3 -c 'import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)' || die "Python >= 3.10 required (found $(python3 -V))"
python3 -m venv --help >/dev/null 2>&1 && python3 -c 'import ensurepip' 2>/dev/null || need_apt+=("python3-venv" "python$(python3 -c 'import sys;print(f"{sys.version_info[0]}.{sys.version_info[1]}")')-venv")
command -v curl >/dev/null || need_apt+=(curl)
if [ ${#need_apt[@]} -gt 0 ]; then
  echo "  installing with apt (asks for your Ubuntu password): ${need_apt[*]}"
  sudo apt-get update -qq && sudo apt-get install -y -qq "${need_apt[@]}" || sudo apt-get install -y -qq openjdk-17-jdk-headless python3-venv curl
fi
JAVA_MAJOR=$(java -version 2>&1 | awk -F'"' '/version/{split($2,a,".");print a[1]}')
[[ "$JAVA_MAJOR" == "17" || "$JAVA_MAJOR" == "21" ]] || die "Java 17/21 not active (found $JAVA_MAJOR). Try: sudo update-alternatives --config java"
JAVA_HOME_DIR=$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")
ok "Java $JAVA_MAJOR at $JAVA_HOME_DIR; $(python3 -V)"

# ---------------------------------------------------------------- 3. python venv
echo "-- 3. Python virtual environment ($VENV)"
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install -q --upgrade pip
ok "venv ready"

# ---------------------------------------------------------------- 4. pick versions that exist
echo "-- 4. Version check (what is actually available right now)"
APACHE_LIST=$(curl -fsSL https://archive.apache.org/dist/spark/ | grep -oE 'spark-4\.[01]\.[0-9]+/' | tr -d / | sed 's/spark-//' | sort -uV || true)
PIP_LIST=$("$VENV/bin/python" -m pip index versions pyspark 2>/dev/null | sed -n 's/^Available versions: //p' | tr ',' '\n' | tr -d ' ' | grep -E '^4\.[01]\.[0-9]+$' | sort -uV || true)
[ -n "$APACHE_LIST" ] || die "could not list Spark releases from archive.apache.org"
[ -n "$PIP_LIST" ] || die "could not list pyspark versions from PyPI"
echo "  Spark binaries 4.0/4.1: $(echo $APACHE_LIST)"
echo "  pyspark on PyPI 4.0/4.1: $(echo $PIP_LIST)"
COMMON=$(comm -12 <(echo "$APACHE_LIST" | sort) <(echo "$PIP_LIST" | sort) | sort -V)
SPARK_VER=$(echo "$COMMON" | grep '^4\.1\.' | tail -1 || true)
[ -n "$SPARK_VER" ] || { SPARK_VER=$(echo "$COMMON" | grep '^4\.0\.' | tail -1 || true); [ -n "$SPARK_VER" ] && warn "no 4.1.x in both places; falling back to $SPARK_VER"; }
[ -n "$SPARK_VER" ] || die "no Spark 4.0/4.1 version available both as binary and on PyPI"
ok "chosen Spark = pyspark = $SPARK_VER"

# ---------------------------------------------------------------- 5. Spark binary (full distribution: has sbin/ cluster scripts)
echo "-- 5. Spark $SPARK_VER binary distribution"
TGZ="spark-${SPARK_VER}-bin-hadoop3.tgz"
SPARK_DIR="$OPT/spark-${SPARK_VER}-bin-hadoop3"
if [ ! -x "$SPARK_DIR/sbin/start-master.sh" ]; then
  cd "$DATA/downloads"
  if [ ! -s "$TGZ" ]; then
    curl -fL --retry 3 -C - -o "$TGZ" "https://dlcdn.apache.org/spark/spark-${SPARK_VER}/${TGZ}" \
      || curl -fL --retry 3 -C - -o "$TGZ" "https://archive.apache.org/dist/spark/spark-${SPARK_VER}/${TGZ}"
  fi
  curl -fsSL -o "$TGZ.sha512" "https://archive.apache.org/dist/spark/spark-${SPARK_VER}/${TGZ}.sha512"
  WANT=$(tr -d ' \n\r' < "$TGZ.sha512" | grep -oiE '[0-9a-f]{128}' | tr 'A-F' 'a-f' | head -1)
  GOT=$(sha512sum "$TGZ" | awk '{print $1}')
  [ "$WANT" == "$GOT" ] || { rm -f "$TGZ"; die "sha512 mismatch for $TGZ (deleted; re-run to download again)"; }
  ok "sha512 verified"
  tar -xzf "$TGZ" -C "$OPT"
  cd "$ROOT"
fi
ln -sfn "$SPARK_DIR" "$OPT/spark"
[ -x "$OPT/spark/sbin/start-master.sh" ] || die "Spark install incomplete (no sbin/start-master.sh)"
ok "Spark installed at $SPARK_DIR (symlink $OPT/spark)"

# ---------------------------------------------------------------- 6. python packages
echo "-- 6. Python packages"
"$VENV/bin/python" -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu   # CPU build (~200 MB), needed by Optuna GPSampler
"$VENV/bin/python" -m pip install -q "pyspark==${SPARK_VER}" -r "$ROOT/requirements.txt"
"$VENV/bin/python" - <<'EOF'
import optuna, pyspark, numpy, pandas, pyarrow, scipy, sklearn, shap, yaml, torch
from packaging.version import Version
assert Version(optuna.__version__) >= Version("4.5"), "Optuna >= 4.5 needed (GPSampler constraints)"
assert hasattr(optuna.samplers, "GPSampler") and hasattr(optuna.samplers, "QMCSampler")
print(f"  [ok]   pyspark {pyspark.__version__}, optuna {optuna.__version__}, numpy {numpy.__version__}, pandas {pandas.__version__}, pyarrow {pyarrow.__version__}")
EOF

# ---------------------------------------------------------------- 7. env file + lock file
echo "-- 7. Environment files"
cat > "$HOME/.bd29env" <<EOF
# written by BD-29 scripts/01_setup_env.sh on $(date '+%F %T')
export BD29_ROOT="$ROOT"
export BD29_DATA="$DATA"
export JAVA_HOME="$JAVA_HOME_DIR"
export SPARK_HOME="$OPT/spark"
export BD29_VENV="$VENV"
export PYSPARK_PYTHON="$VENV/bin/python"
export PYSPARK_DRIVER_PYTHON="$VENV/bin/python"
export PATH="$VENV/bin:\$SPARK_HOME/bin:\$PATH"
EOF
source "$HOME/.bd29env"
BIN_VER=$("$SPARK_HOME/bin/spark-submit" --version 2>&1 | grep -oE 'version [0-9]+\.[0-9]+\.[0-9]+' | head -1 | awk '{print $2}')
PY_VER=$("$VENV/bin/python" -c 'import pyspark;print(pyspark.__version__)')
[ "$BIN_VER" == "$PY_VER" ] || die "version mismatch: Spark binary $BIN_VER vs pyspark $PY_VER"
ok "Spark binary $BIN_VER == pyspark $PY_VER"

{
  echo "# BD-29 environment.lock - generated $(date '+%F %T %Z') by scripts/01_setup_env.sh"
  echo "os: $(. /etc/os-release; echo "$PRETTY_NAME") / kernel $(uname -r)"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)  (nproc=$CORES)"
  echo "ram_visible_gb: $MEM_GB"
  echo "java: $(java -version 2>&1 | head -1)"
  echo "spark_binary: $BIN_VER ($TGZ)"
  echo "python: $("$VENV/bin/python" -V 2>&1)"
  echo "packages:"
  "$VENV/bin/python" -m pip freeze | grep -iE '^(pyspark|optuna|torch|numpy|pandas|pyarrow|scipy|scikit-learn|shap|pyyaml|matplotlib)==' | sed 's/^/  /'
} > "$ROOT/environment.lock"
ok "wrote environment.lock"

echo
echo "Log: $LOG"
echo "RESULT: PASS (warnings: $WARNINGS)"
