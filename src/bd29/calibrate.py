"""One calibration trial, submitted by scripts/05_calibrate.sh with the allocation's --conf flags.

Times every phase of a trial so we know where the minutes go:
  startup  : spark-submit -> SparkSession ready + executors registered   (paid by EVERY trial)
  load     : read Parquet, assemble feature vector, repartition, cache   (scales with data size)
  fit      : MLlib .fit()                                                (what tuning changes)
  eval     : AUC on the fixed validation set
Prints one line: CALIB {...json...}. Step 2 turns this into the real training wrapper.
"""
from __future__ import annotations

import argparse
import json
import os
import time

from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import SparkSession

FEATURES = [f"f{i}" for i in range(1, 29)]


def build_model(name: str, heavy: bool, seed: int):
    if name == "lr":
        return LogisticRegression(maxIter=200 if heavy else 100)
    if name == "rf":
        return RandomForestClassifier(numTrees=100, maxDepth=10, seed=seed) if heavy else RandomForestClassifier(seed=seed)
    if name == "gbt":
        return GBTClassifier(maxIter=60, maxDepth=8, seed=seed) if heavy else GBTClassifier(seed=seed)
    raise ValueError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lr", "rf", "gbt"], required=True)
    ap.add_argument("--fidelity", choices=["p10", "p25", "p100"], default="p100")
    ap.add_argument("--heavy", action="store_true", help="use a heavy hyperparameter setting")
    ap.add_argument("--instances", type=int, required=True)
    ap.add_argument("--seed", type=int, default=29)
    a = ap.parse_args()
    submit_ts = float(os.environ.get("BD29_SUBMIT_TS", time.time()))
    data = os.path.join(os.environ["BD29_DATA"], "higgs")

    spark = SparkSession.builder.appName(f"bd29-calib-{a.model}-{a.fidelity}").getOrCreate()
    sc = spark.sparkContext
    sc.setLogLevel("ERROR")
    t = time.time()
    while time.time() - t < 60 and sc._jsc.sc().getExecutorMemoryStatus().size() - 1 < a.instances:
        time.sleep(0.25)
    got_exec = sc._jsc.sc().getExecutorMemoryStatus().size() - 1
    t_ready = time.time()

    parts = int(sc.getConf().get("spark.default.parallelism"))
    asm = VectorAssembler(inputCols=FEATURES, outputCol="features")
    train = asm.transform(spark.read.parquet(f"{data}/train_{a.fidelity}")).select("label", "features").repartition(parts).cache()
    val = asm.transform(spark.read.parquet(f"{data}/val")).select("label", "features").repartition(parts).cache()
    n_train, n_val = train.count(), val.count()
    t_loaded = time.time()

    model = build_model(a.model, a.heavy, a.seed).fit(train)
    t_fit = time.time()
    auc = BinaryClassificationEvaluator(metricName="areaUnderROC").evaluate(model.transform(val))
    t_eval = time.time()

    conf = sc.getConf()
    cores_total = int(conf.get("spark.cores.max"))
    out = {
        "model": a.model, "heavy": a.heavy, "fidelity": a.fidelity, "n_train": n_train, "n_val": n_val,
        "instances_asked": a.instances, "instances_got": got_exec,
        "cores_each": int(conf.get("spark.executor.cores")), "cores_total": cores_total,
        "memory": conf.get("spark.executor.memory"), "partitions": parts,
        "startup_s": round(t_ready - submit_ts, 2), "load_s": round(t_loaded - t_ready, 2),
        "fit_s": round(t_fit - t_loaded, 2), "eval_s": round(t_eval - t_fit, 2),
        "in_app_s": round(t_eval - submit_ts, 2), "val_auc": round(auc, 5),
        "core_seconds_fit": round(cores_total * (t_fit - t_loaded), 1),
    }
    print("CALIB " + json.dumps(out), flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
