"""Cluster-resource mapping and validation (shared by every step).

Spark standalone facts this module encodes (verified in Step 1, see LOGBOOK S1-02):
  * spark.executor.instances is IGNORED by the standalone master: it keeps launching executors
    until the app's core cap is hit. The executor count is therefore set by
        spark.cores.max = instances * cores_per_executor   together with   spark.executor.cores.
  * If instances * executor.memory exceeds the worker's memory, the master silently launches
    FEWER executors (no error). So we (a) never propose such a point, (b) re-check before submit,
    and (c) every trial records the executor count it actually received.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, asdict

WORKER_CORES = int(os.environ.get("BD29_WORKER_CORES", 8))      # env override only for sandbox tests
WORKER_MEM_GB = float(os.environ.get("BD29_WORKER_MEM_GB", 8.0))
OVERHEAD_MIN_GB = 0.384  # Spark executor memory overhead = max(384 MB, 10% of executor memory)
OVERHEAD_FRAC = 0.10
MIN_MEM_GB = 1.0
MEM_STEP_GB = 0.5


@dataclass(frozen=True)
class Allocation:
    instances: int
    cores: int
    memory_gb: float
    partitions: int

    @property
    def total_cores(self) -> int:
        return self.instances * self.cores

    def spark_conf(self) -> dict[str, str]:
        return {
            "spark.executor.cores": str(self.cores),
            "spark.cores.max": str(self.total_cores),          # controls executor count in standalone
            "spark.executor.instances": str(self.instances),   # ignored by standalone; kept for the record
            "spark.executor.memory": f"{int(round(self.memory_gb * 1024))}m",
            "spark.default.parallelism": str(self.partitions),
            "spark.sql.shuffle.partitions": str(self.partitions),
        }

    def as_dict(self) -> dict:
        d = asdict(self)
        d["total_cores"] = self.total_cores
        return d


def max_cores_per_executor(instances: int) -> int:
    return WORKER_CORES // instances


def overhead_gb(memory_gb: float) -> float:
    return max(OVERHEAD_MIN_GB, OVERHEAD_FRAC * memory_gb)


def physical_gb(a: "Allocation") -> float:
    """Real RAM an allocation occupies: heap + off-heap overhead, per executor."""
    return a.instances * (a.memory_gb + overhead_gb(a.memory_gb))


def max_memory_gb(instances: int) -> float:
    """Largest executor memory (0.5 GB steps) with instances * (mem + overhead(mem)) <= worker memory."""
    m = math.floor((WORKER_MEM_GB / instances) / MEM_STEP_GB) * MEM_STEP_GB
    while m > MIN_MEM_GB and instances * (m + overhead_gb(m)) > WORKER_MEM_GB + 1e-9:
        m -= MEM_STEP_GB
    return m


def map_allocation(instances: int, core_frac: float, mem_frac: float, partitions_log2: float) -> Allocation:
    """Reparameterisation: unit-box sample -> always-feasible allocation."""
    if not 1 <= instances <= 4:
        raise ValueError("instances must be in [1, 4]")
    instances = min(instances, WORKER_CORES)
    cmax = max_cores_per_executor(instances)
    cores = 1 + int(round(min(max(core_frac, 0.0), 1.0) * (cmax - 1)))
    mmax = max_memory_gb(instances)
    mem = MIN_MEM_GB + min(max(mem_frac, 0.0), 1.0) * (mmax - MIN_MEM_GB)
    mem = max(MIN_MEM_GB, math.floor(mem / MEM_STEP_GB) * MEM_STEP_GB)
    parts = int(round(2 ** min(max(partitions_log2, 3.0), 7.0)))
    return Allocation(instances, cores, mem, parts)


def violations(a: Allocation) -> list[str]:
    """Return a list of constraint violations (empty list == feasible)."""
    v = []
    if a.instances < 1 or a.cores < 1:
        v.append("instances and cores must be >= 1")
    if a.total_cores > WORKER_CORES:
        v.append(f"total cores {a.total_cores} > worker cores {WORKER_CORES}")
    need = physical_gb(a)
    if need > WORKER_MEM_GB + 1e-9:
        v.append(f"memory {a.instances} x ({a.memory_gb} + {overhead_gb(a.memory_gb):.3f} overhead) = {need:.2f} GB > {WORKER_MEM_GB} GB")
    if a.memory_gb < MIN_MEM_GB:
        v.append(f"executor memory {a.memory_gb} GB < {MIN_MEM_GB} GB")
    if not 4 <= a.partitions <= 128:
        v.append(f"partitions {a.partitions} outside [8, 128]")
    return v


REFERENCE = (Allocation(instances=2, cores=4, memory_gb=3.5, partitions=16) if WORKER_CORES >= 8
             else Allocation(instances=2, cores=max(1, WORKER_CORES // 2), memory_gb=1.0, partitions=8))
