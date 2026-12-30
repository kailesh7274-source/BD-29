"""Search spaces, MLlib defaults and Sobol warm-up points (from configs/plan.yaml)."""
from __future__ import annotations

import math

import numpy as np
import optuna
from optuna.distributions import FloatDistribution, IntDistribution
from scipy.stats import qmc

from .resources import Allocation, REFERENCE, map_allocation

MODELS = ("lr", "rf", "gbt")

HP_SPACE: dict[str, dict[str, optuna.distributions.BaseDistribution]] = {
    "lr": {
        "regParam": FloatDistribution(1e-4, 1.0, log=True),
        "elasticNetParam": FloatDistribution(0.0, 1.0),
        "maxIter": IntDistribution(10, 200),
    },
    "rf": {
        "numTrees": IntDistribution(10, 150),
        "maxDepth": IntDistribution(3, 12),
        "maxBins": IntDistribution(16, 128),
        "subsamplingRate": FloatDistribution(0.5, 1.0),
    },
    "gbt": {
        "maxIter": IntDistribution(10, 80),
        "maxDepth": IntDistribution(2, 8),
        "stepSize": FloatDistribution(0.01, 0.3, log=True),
        "subsamplingRate": FloatDistribution(0.5, 1.0),
    },
}

RES_SPACE: dict[str, optuna.distributions.BaseDistribution] = {
    "instances": IntDistribution(1, 4),
    "core_frac": FloatDistribution(0.0, 1.0),
    "mem_frac": FloatDistribution(0.0, 1.0),
    "partitions_log2": FloatDistribution(3.0, 7.0),
}

# Spark MLlib's own defaults (pyspark.ml 4.x)
MLLIB_DEFAULTS = {
    "lr": {"regParam": 0.0, "elasticNetParam": 0.0, "maxIter": 100},
    "rf": {"numTrees": 20, "maxDepth": 5, "maxBins": 32, "subsamplingRate": 1.0},
    "gbt": {"maxIter": 20, "maxDepth": 5, "stepSize": 0.1, "subsamplingRate": 1.0},
}


def suggest(trial: optuna.Trial, space: dict) -> dict:
    out = {}
    for name, d in space.items():
        if isinstance(d, IntDistribution):
            out[name] = trial.suggest_int(name, d.low, d.high)
        else:
            out[name] = trial.suggest_float(name, d.low, d.high, log=d.log)
    return out


def split_params(model: str, params: dict) -> tuple[dict, Allocation | None]:
    hp = {k: params[k] for k in HP_SPACE[model] if k in params}
    if all(k in params for k in RES_SPACE):
        alloc = map_allocation(int(params["instances"]), params["core_frac"], params["mem_frac"], params["partitions_log2"])
    else:
        alloc = None
    return hp, alloc


def unit_to_value(u: float, d) -> float | int:
    if isinstance(d, IntDistribution):
        return int(min(d.high, d.low + math.floor(u * (d.high - d.low + 1))))
    if d.log:
        return float(math.exp(math.log(d.low) + u * (math.log(d.high) - math.log(d.low))))
    return float(d.low + u * (d.high - d.low))


def sobol_points(space: dict, n: int, seed: int) -> list[dict]:
    """n scrambled-Sobol points mapped into the space (n need not be a power of 2)."""
    names = list(space)
    m = max(1, math.ceil(math.log2(max(n, 2))))
    u = qmc.Sobol(d=len(names), scramble=True, seed=seed).random_base2(m)[:n]
    return [{k: unit_to_value(float(x), space[k]) for k, x in zip(names, row)} for row in u]


def reference_resource_params() -> dict:
    """Unit-box values that map exactly to the reference allocation (used to record default/seq stage 1)."""
    return REFERENCE.as_dict()


def config_key(model: str, hp: dict, alloc: Allocation, fidelity: str) -> str:
    hp_s = ",".join(f"{k}={hp[k]:.6g}" if isinstance(hp[k], float) else f"{k}={hp[k]}" for k in sorted(hp))
    return f"{model}|{hp_s}|{alloc.instances}x{alloc.cores}x{alloc.memory_gb}p{alloc.partitions}|{fidelity}"
