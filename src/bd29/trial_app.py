"""ONE trial = ONE Spark application. Submitted by bd29.harness via spark-submit.

argv[1] = JSON spec: {"model","hp","fidelity","seed","instances"}
Prints exactly one line:  TRIAL {...json...}
Resource settings arrive as --conf flags (they cannot change inside a running application).
"""
import json
import os
import sys
import time

from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import SparkSession

FEATURES = [f"f{i}" for i in range(1, 29)]


def build(model, hp, seed):
    if model == "lr":
        return LogisticRegression(regParam=float(hp["regParam"]), elasticNetParam=float(hp["elasticNetParam"]),
                                  maxIter=int(hp["maxIter"]))
    if model == "rf":
        return RandomForestClassifier(numTrees=int(hp["numTrees"]), maxDepth=int(hp["maxDepth"]),
                                      maxBins=int(hp["maxBins"]), subsamplingRate=float(hp["subsamplingRate"]),
                                      seed=seed)
    if model == "gbt":
        return GBTClassifier(maxIter=int(hp["maxIter"]), maxDepth=int(hp["maxDepth"]), stepSize=float(hp["stepSize"]),
                             subsamplingRate=float(hp["subsamplingRate"]), seed=seed)
    raise ValueError(model)


def main():
    spec = json.loads(sys.argv[1])
    submit_ts = float(os.environ.get("BD29_SUBMIT_TS", time.time()))
    data = os.path.join(os.environ["BD29_DATA"], "higgs")
    spark = SparkSession.builder.appName(f"bd29-{spec['model']}-{spec['fidelity']}").getOrCreate()
    sc = spark.sparkContext
    sc.setLogLevel("ERROR")
    want = int(spec["instances"])
    t = time.time()
    while time.time() - t < 90 and sc._jsc.sc().getExecutorMemoryStatus().size() - 1 < want:
        time.sleep(0.25)
    time.sleep(1.0)
    got = sc._jsc.sc().getExecutorMemoryStatus().size() - 1
    t_ready = time.time()
    if got != want:
        print("TRIAL " + json.dumps({"status": "executor_mismatch", "instances_got": got}), flush=True)
        spark.stop()
        return

    parts = int(sc.getConf().get("spark.default.parallelism"))
    asm = VectorAssembler(inputCols=FEATURES, outputCol="features")
    train = asm.transform(spark.read.parquet(f"{data}/train_{spec['fidelity']}")).select("label", "features").repartition(parts).cache()
    val = asm.transform(spark.read.parquet(f"{data}/val")).select("label", "features").repartition(parts).cache()
    n_train, n_val = train.count(), val.count()
    t_loaded = time.time()
    model = build(spec["model"], spec["hp"], int(spec["seed"])).fit(train)
    t_fit = time.time()
    auc = BinaryClassificationEvaluator(metricName="areaUnderROC").evaluate(model.transform(val))
    t_eval = time.time()
    print("TRIAL " + json.dumps({
        "status": "ok", "instances_got": got, "n_train": n_train, "n_val": n_val, "val_auc": auc,
        "startup_s": round(t_ready - submit_ts, 3), "load_s": round(t_loaded - t_ready, 3),
        "fit_s": round(t_fit - t_loaded, 3), "eval_s": round(t_eval - t_fit, 3),
    }), flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
