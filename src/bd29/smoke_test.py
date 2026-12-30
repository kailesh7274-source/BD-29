"""Submitted by scripts/03_smoke_test.sh with one allocation's --conf flags.

Waits for executors to register, runs a tiny job, then asks the driver's REST API what it really
got (executor count, cores, memory) and prints one machine-readable line: SMOKE {...json...}
"""
import json
import sys
import time
import urllib.request

from pyspark.sql import SparkSession

want_exec = int(sys.argv[1])
spark = SparkSession.builder.appName(f"bd29-smoke-{want_exec}x").getOrCreate()
sc = spark.sparkContext
t0 = time.time()
while time.time() - t0 < 60:
    if sc._jsc.sc().getExecutorMemoryStatus().size() - 1 >= want_exec:
        break
    time.sleep(0.5)
time.sleep(3)  # let any extra (unwanted) executors show up too, so we would catch them
register_s = round(time.time() - t0, 1)

parts = int(sc.getConf().get("spark.default.parallelism", "8"))
job_t = time.time()
total = sc.parallelize(range(2_000_000), parts).map(lambda x: x % 7).sum()
job_s = round(time.time() - job_t, 2)

ui = sc.uiWebUrl
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
execs = json.load(opener.open(f"{ui}/api/v1/applications/{sc.applicationId}/executors", timeout=10))
workers = [e for e in execs if e["id"] != "driver"]
print("SMOKE " + json.dumps({
    "app_id": sc.applicationId,
    "executors": len(workers),
    "cores_each": sorted({e["totalCores"] for e in workers}),
    "storage_mem_mb_each": sorted({round(e["maxMemory"] / 2**20) for e in workers}),
    "register_s": register_s,
    "job_s": job_s,
    "job_ok": total == sum(x % 7 for x in range(2_000_000)),
}), flush=True)
spark.stop()
