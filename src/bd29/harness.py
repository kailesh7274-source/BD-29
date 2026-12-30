"""Trial harness: validate -> spark-submit -> parse -> append to results/trials.jsonl.

Every trial record is self-contained (model, hyperparameters, allocation asked and received,
timings, AUC, core-seconds, status), so analysis and resume work from this one file.

Status values
  ok                 normal trial
  timeout            exceeded the trial timeout; COUNTS as a spent trial, recorded with AUC 0.5 and
                     core-seconds = cores x timeout (penalty, so tuners learn to avoid it)
  oom                an executor ran out of memory (Spark exit code 52 / OutOfMemoryError). A property
                     of the configuration, not a glitch: COUNTS as a spent trial with AUC 0.5 and
                     core-seconds = cores x wall time used; NOT retried (LOGBOOK S3-01)
  executor_mismatch  cluster gave a different executor count; retried, not counted
  error              crash; retried, not counted
  infeasible         rejected by the validator before submit; not counted
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from pathlib import Path

from .resources import Allocation, violations, physical_gb

ROOT = Path(os.environ.get("BD29_ROOT", Path(__file__).resolve().parents[2]))
RESULTS = ROOT / "results"
TRIALS = RESULTS / "trials.jsonl"
TIMEOUT_S = int(os.environ.get("BD29_TRIAL_TIMEOUT_S", 600))
RETRIES = 2


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    with open(ROOT / "logs" / "run_all.progress.log", "a") as f:
        f.write(line + "\n")


def load_trials() -> list[dict]:
    if not TRIALS.exists():
        return []
    out = []
    for line in TRIALS.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a half-written last line after a power cut is skipped
    return out


def _append(rec: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    with open(TRIALS, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def cluster_alive() -> bool:
    try:
        import urllib.request
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        d = json.load(opener.open("http://localhost:8080/json/", timeout=5))
        return any(w["state"] == "ALIVE" for w in d["workers"])
    except Exception:
        return False


def ensure_cluster() -> None:
    if cluster_alive():
        return
    log("cluster not alive -> restarting")
    subprocess.run(["bash", str(ROOT / "scripts" / "02_cluster.sh"), "restart"], check=False)
    time.sleep(5)


def run_trial(*, study: str, model: str, seed: int, hp: dict, alloc: Allocation, fidelity: str = "p100",
              tags: dict | None = None) -> dict:
    """Run one trial (with retries for non-counting failures) and return its record."""
    base = {
        "trial_id": uuid.uuid4().hex[:12], "study": study, "model": model, "seed": seed, "fidelity": fidelity,
        "hp": hp, "alloc": alloc.as_dict(), "physical_gb": round(physical_gb(alloc), 3), **(tags or {}),
    }
    v = violations(alloc)
    if v:
        rec = {**base, "status": "infeasible", "violations": v, "counted": False, "ts": time.time()}
        _append(rec)
        log(f"{study} {model} s{seed}: INFEASIBLE {v}")
        return rec

    conf = alloc.spark_conf()
    spark_submit = os.path.join(os.environ["SPARK_HOME"], "bin", "spark-submit")
    rec = None
    for attempt in range(1, RETRIES + 2):
        ensure_cluster()
        cmd = [spark_submit]
        for k, val in conf.items():
            cmd += ["--conf", f"{k}={val}"]
        cmd += [str(ROOT / "src" / "bd29" / "trial_app.py"),
                json.dumps({"model": model, "hp": hp, "fidelity": fidelity, "seed": seed, "instances": alloc.instances})]
        t0 = time.time()
        env = {**os.environ, "BD29_SUBMIT_TS": str(t0)}
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S, env=env)
            wall = time.time() - t0
            line = next((l[6:] for l in p.stdout.splitlines() if l.startswith("TRIAL ")), None)
            out = json.loads(line) if line else {"status": "error", "stderr_tail": p.stderr[-1500:]}
            if out.get("status") == "error" and ("exited with code 52" in p.stderr or "OutOfMemoryError" in p.stderr):
                out["status"] = "oom"
        except subprocess.TimeoutExpired:
            wall = time.time() - t0
            out = {"status": "timeout"}
            subprocess.run(["pkill", "-f", "bd29/trial_app.py"], check=False)  # kill the stuck driver
            time.sleep(3)

        status = out.get("status", "error")
        rec = {**base, **out, "attempt": attempt, "wall_s": round(wall, 3), "ts": time.time()}
        if status == "ok":
            rec["core_seconds"] = round(alloc.total_cores * wall, 2)
            rec["counted"] = True
        elif status == "timeout":
            rec.update(val_auc=0.5, core_seconds=round(alloc.total_cores * TIMEOUT_S, 2), counted=True)
        elif status == "oom":
            rec.update(val_auc=0.5, core_seconds=round(alloc.total_cores * wall, 2), counted=True)
            subprocess.run(["pkill", "-f", "bd29/trial_app.py"], check=False)
        else:
            rec["counted"] = False
        _append(rec)
        tag = f"{study} {model} s{seed} {fidelity} {alloc.instances}x{alloc.cores}c {alloc.memory_gb}G p{alloc.partitions}"
        if status in ("ok", "timeout", "oom"):
            log(f"{tag}: {status} auc={rec['val_auc']:.4f} wall={wall:.0f}s cs={rec['core_seconds']:.0f}")
            return rec
        log(f"{tag}: {status} (attempt {attempt}) {out.get('stderr_tail', '')[-300:]}")
        time.sleep(5)
    return rec
