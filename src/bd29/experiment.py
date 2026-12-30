"""BD-29 experiment driver: Default / Random / Sequential / Joint BO + RQ3 pilot + repeats.

    python -m bd29.experiment               # everything, in priority order, resumable
    python -m bd29.experiment --phase pilot # one phase only
    python -m bd29.experiment --status      # progress + ETA, runs nothing

Run order (so useful results exist as early as possible):
  1. seed 0   : all models x all methods        -> first RQ1 comparison
  2. pilot    : 48 Sobol configs x 3 fidelities -> RQ3 (and unbiased data for RQ2)
  3. seeds 1-5: all models x all methods        -> statistics for RQ1
  4. repeats  : best config of every run re-run 3x -> runtime-noise estimate
Resume: every finished trial is in results/trials.jsonl; on restart each study is rebuilt from
that file and continues where it stopped. Killing the process at any time is safe.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
import zlib
from pathlib import Path

import optuna
import yaml
from optuna.distributions import BaseDistribution

from . import harness
from .harness import load_trials, log, run_trial
from .resources import REFERENCE, map_allocation
from .space import HP_SPACE, MLLIB_DEFAULTS, RES_SPACE, sobol_points, split_params

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

PLAN = yaml.safe_load(open(harness.ROOT / "configs" / "plan.yaml"))
EXP = PLAN["experiment"]
B = int(os.environ.get("BD29_B", EXP["budget_B"]))
SEEDS = int(os.environ.get("BD29_SEEDS", EXP["seeds"]))
MODELS = os.environ.get("BD29_MODELS", ",".join(EXP["models"])).split(",")
PILOT_N = int(os.environ.get("BD29_PILOT_N", PLAN["rq3_pilot"]["configs"]))
REPEATS = int(os.environ.get("BD29_REPEATS", 3))
FIDELITIES = ("p10", "p25", "p100")
JOINT_WARM = max(1, round(0.3 * B))
SEQ1 = B // 2
SEQ2 = B - SEQ1
SEQ_WARM = max(1, round(0.3 * SEQ1))
METHODS = ("default", "random", "sequential", "joint_bo")


def gp_sampler(seed: int, n_startup: int) -> optuna.samplers.BaseSampler:
    if os.environ.get("BD29_SAMPLER_FALLBACK") == "tpe":          # sandbox tests without torch only
        return optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_startup, multivariate=True)
    return optuna.samplers.GPSampler(seed=seed, n_startup_trials=n_startup, deterministic_objective=False)


def done(trials, **match) -> list[dict]:
    return [t for t in trials if t.get("counted") and all(t.get(k) == v for k, v in match.items())]


def objectives(rec: dict) -> list[float]:
    return [float(rec["val_auc"]), math.log10(max(float(rec["core_seconds"]), 1.0))]


def run_optuna(*, model: str, method: str, seed: int, stage: str, space: dict[str, BaseDistribution],
               n: int, sampler: optuna.samplers.BaseSampler, warm: int, fixed_hp: dict | None = None,
               fixed_alloc=None) -> list[dict]:
    """Generic ask/tell loop over `space`, rebuilt from earlier trials so it resumes exactly."""
    study = optuna.create_study(directions=["maximize", "minimize"], sampler=sampler)
    prev = done(load_trials(), study=method, model=model, seed=seed, stage=stage)
    for r in prev:
        study.add_trial(optuna.trial.create_trial(params=r["opt_params"], distributions=space, values=objectives(r)))
    warm_pts = sobol_points(space, warm, seed=1000 * seed + zlib.crc32(f"{model}|{method}|{stage}".encode()) % 997)
    while len(prev) < n:
        if len(prev) < warm:
            study.enqueue_trial(warm_pts[len(prev)])
        trial = study.ask(space)
        p = trial.params
        hp = {**(fixed_hp or {}), **{k: p[k] for k in HP_SPACE[model] if k in p}}
        alloc = fixed_alloc or map_allocation(int(p["instances"]), p["core_frac"], p["mem_frac"], p["partitions_log2"])
        rec = run_trial(study=method, model=model, seed=seed, hp=hp, alloc=alloc,
                        tags={"method": method, "stage": stage, "opt_params": p, "trial_no": len(prev),
                              "warmup": len(prev) < warm})
        if rec.get("counted"):
            study.tell(trial, objectives(rec))
            prev.append(rec)
        else:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            fails = [t for t in load_trials() if t.get("study") == method and t.get("model") == model
                     and t.get("seed") == seed and t.get("stage") == stage and not t.get("counted")]
            if len(fails) >= 3 * (n + 5):
                log(f"giving up on {method} {model} s{seed} {stage}: too many failures")
                break
    return prev


def run_default(model: str, seed: int) -> None:
    if done(load_trials(), study="default", model=model, seed=seed):
        return
    run_trial(study="default", model=model, seed=seed, hp=MLLIB_DEFAULTS[model], alloc=REFERENCE,
              tags={"method": "default", "stage": "single"})


def run_random(model: str, seed: int) -> None:
    space = {**HP_SPACE[model], **RES_SPACE}
    run_optuna(model=model, method="random", seed=seed, stage="joint", space=space, n=B,
               sampler=optuna.samplers.RandomSampler(seed=seed), warm=0)


def run_joint(model: str, seed: int) -> None:
    space = {**HP_SPACE[model], **RES_SPACE}
    run_optuna(model=model, method="joint_bo", seed=seed, stage="joint", space=space, n=B,
               sampler=gp_sampler(seed, JOINT_WARM), warm=JOINT_WARM)


def run_sequential(model: str, seed: int) -> None:
    s1 = run_optuna(model=model, method="sequential", seed=seed, stage="s1_hyperparams", space=HP_SPACE[model],
                    n=SEQ1, sampler=gp_sampler(seed, SEQ_WARM), warm=SEQ_WARM, fixed_alloc=REFERENCE)
    if not s1:
        return
    best = max(s1, key=lambda r: r["val_auc"])
    run_optuna(model=model, method="sequential", seed=seed, stage="s2_resources", space=RES_SPACE, n=SEQ2,
               sampler=gp_sampler(seed + 50, SEQ_WARM), warm=SEQ_WARM, fixed_hp=best["hp"])


RUNNERS = {"default": run_default, "random": run_random, "sequential": run_sequential, "joint_bo": run_joint}


def run_seed(seed: int) -> None:
    for model in MODELS:
        for method in METHODS:
            log(f"== {method} | {model} | seed {seed} ==")
            RUNNERS[method](model, seed)
        write_progress()


def run_pilot() -> None:
    for mi, model in enumerate(MODELS):
        pts = sobol_points({**HP_SPACE[model], **RES_SPACE}, PILOT_N, seed=2026 + mi)
        have = {(t["pilot_idx"], t["fidelity"]) for t in done(load_trials(), study="pilot", model=model)}
        log(f"== pilot | {model} | {len(have)}/{PILOT_N * 3} done ==")
        for i, p in enumerate(pts):
            hp, alloc = split_params(model, p)
            for fid in FIDELITIES:
                if (i, fid) in have:
                    continue
                run_trial(study="pilot", model=model, seed=0, hp=hp, alloc=alloc, fidelity=fid,
                          tags={"method": "pilot", "stage": "pilot", "pilot_idx": i, "opt_params": p})
        write_progress()


def run_repeats() -> None:
    trials = load_trials()
    for model in MODELS:
        for method in METHODS:
            for seed in range(SEEDS):
                runs = done(trials, study=method, model=model, seed=seed)
                if not runs:
                    continue
                best = max(runs, key=lambda r: r["val_auc"])
                have = len(done(trials, study="repeat", model=model, seed=seed, of_method=method))
                for k in range(have, REPEATS):
                    a = best["alloc"]
                    from .resources import Allocation
                    alloc = Allocation(a["instances"], a["cores"], a["memory_gb"], a["partitions"])
                    run_trial(study="repeat", model=model, seed=seed, hp=best["hp"], alloc=alloc,
                              tags={"method": "repeat", "stage": "repeat", "of_method": method,
                                    "of_trial": best["trial_id"], "rep": k})
        write_progress()


def plan_counts() -> dict:
    per_seed = len(MODELS) * (1 + 3 * B)
    return {"main": SEEDS * per_seed, "pilot": len(MODELS) * PILOT_N * 3,
            "repeats": len(MODELS) * len(METHODS) * SEEDS * REPEATS}


def write_progress() -> dict:
    t = [x for x in load_trials() if x.get("counted")]
    got = {"main": sum(x["study"] in METHODS for x in t), "pilot": sum(x["study"] == "pilot" for x in t),
           "repeats": sum(x["study"] == "repeat" for x in t)}
    want = plan_counts()
    walls = [x["wall_s"] for x in t[-60:]] or [60.0]
    remaining = sum(max(0, want[k] - got[k]) for k in want)
    eta_h = remaining * (sum(walls) / len(walls)) / 3600
    seeds_done = [s for s in range(SEEDS) if all(
        len(done(t, study=m, model=mo, seed=s)) >= (1 if m == "default" else B) for mo in MODELS for m in METHODS)]
    prog = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "done": got, "planned": want,
            "complete_seeds": seeds_done, "remaining_trials": remaining, "eta_hours": round(eta_h, 1)}
    (harness.RESULTS / "progress.json").write_text(json.dumps(prog, indent=2))
    return prog


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["all", "seed0", "pilot", "seeds", "repeats"], default="all")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.status:
        print(json.dumps(write_progress(), indent=2))
        return
    log(f"start: models={MODELS} seeds={SEEDS} B={B} pilot={PILOT_N} repeats={REPEATS} plan={plan_counts()}")
    if a.phase in ("all", "seed0"):
        run_seed(0)
    if a.phase in ("all", "pilot"):
        run_pilot()
    if a.phase in ("all", "seeds"):
        for s in range(1, SEEDS):
            run_seed(s)
    if a.phase in ("all", "repeats"):
        run_repeats()
    log(f"finished phase {a.phase}: {write_progress()}")


if __name__ == "__main__":
    main()
