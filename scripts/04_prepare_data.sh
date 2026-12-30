#!/usr/bin/env bash
# BD-29 Step 1d: download HIGGS (2.6 GB) and build test / val / nested train splits as Parquet.
#     bash scripts/04_prepare_data.sh
# Resumable: a half-finished download continues where it stopped.
set -euo pipefail
source "$HOME/.bd29env"
cd "$BD29_ROOT"; mkdir -p logs results
LOG="logs/04_prepare_data_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
RAW_DIR="$BD29_DATA/raw"; mkdir -p "$RAW_DIR"
GZ="$RAW_DIR/HIGGS.csv.gz"
EXPECT_BYTES_MIN=2700000000   # HIGGS.csv.gz is ~2.8e9 bytes (2.6 GiB)

echo "== 1. Download HIGGS =="
if [ -s "$GZ" ] && [ "$(stat -c %s "$GZ")" -ge "$EXPECT_BYTES_MIN" ] && gzip -t "$GZ" 2>/dev/null; then
  echo "  [ok] already downloaded and gzip-valid: $GZ"
else
  curl -fL --retry 5 -C - -o "$GZ" "https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz" \
  || curl -fL --retry 5 -C - -o "$GZ" "https://www.igb.uci.edu/~pfbaldi/physics/data/higgs/HIGGS.csv.gz" \
  || { echo "  direct .gz failed; trying the UCI zip"; ZIP="$RAW_DIR/higgs.zip";
       curl -fL --retry 5 -C - -o "$ZIP" "https://archive.ics.uci.edu/static/public/280/higgs.zip";
       "$BD29_VENV/bin/python" -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); n=[m for m in z.namelist() if m.lower().endswith('.csv.gz')][0]; open(sys.argv[2],'wb').write(z.read(n))" "$ZIP" "$GZ"; }
  echo "  checking gzip integrity (1-2 min)..."
  gzip -t "$GZ" || { echo "  corrupt download; delete $GZ and re-run"; echo "RESULT: FAIL"; exit 1; }
fi
echo "  size: $(du -h "$GZ" | cut -f1)"

echo "== 2. Build splits (one streaming pass, ~10-20 min) =="
PYTHONPATH="$BD29_ROOT/src" "$BD29_VENV/bin/python" -m bd29.data.prepare_higgs --raw "$GZ" --out "$BD29_DATA/higgs"
cp "$BD29_DATA/higgs/manifest.json" results/data_manifest.json
cp "$BD29_DATA/higgs/validation_report.md" results/data_validation_report.md

echo "== 3. Spark can read it =="
"$BD29_VENV/bin/python" - <<EOF
from pyspark.sql import SparkSession
s = SparkSession.builder.master("local[2]").config("spark.ui.enabled","false").getOrCreate()
for k in ["train_p10","train_p25","train_p100","val","test"]:
    df = s.read.parquet("$BD29_DATA/higgs/"+k)
    print(f"  [ok] spark reads {k:<10} rows={df.count():>9,} cols={len(df.columns)}")
s.stop()
EOF
echo "Report: results/data_validation_report.md   Log: $LOG"
echo "RESULT: PASS"
