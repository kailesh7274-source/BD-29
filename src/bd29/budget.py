"""Turn calibration trials into a per-trial cost model and an updated compute budget.

    python -m bd29.budget results/calibration.jsonl results/calibration_summary.md

Cost model (same logic as Phase 0, now with numbers measured on this laptop):
  fixed_s[m] = mean over allocations of (wall - fit)            startup, load, eval, shutdown
  fit_s[m]   = mean over allocations of fit at default settings
  space_factor[m] = sqrt(fit_heavy / fit_default) at the reference allocation  (geometric middle of
                    the search range; trees only, LR = 1) x 1.5 tail factor for deep/low-core configs
  minutes/trial[m] = (fixed_s + fit_s * space_factor) / 60
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

PLANS = {
    "Recommended (locked): 3 models, 6 seeds, B=20": (["lr", "rf", "gbt"], 6, 20),
    "Leaner: RF+GBT, 6 seeds, B=20": (["rf", "gbt"], 6, 20),
    "Original: 3 models, 3 seeds, B=30": (["lr", "rf", "gbt"], 3, 30),
}
PILOT_CFGS, REPEATS, MARGIN = 48, 3, 1.3


def main(src: str, dst: str) -> None:
    rows = [json.loads(l) for l in Path(src).read_text().splitlines() if l.strip()]
    ref = lambda r: r["cores_total"] == 8 and r["instances_got"] == 2  # reference allocation 2x4
    out = ["# Calibration summary (measured on this laptop)", ""]

    out += ["## Trials", "", "| model | fid | heavy | alloc | executors got/asked | startup s | load s | fit s | wall s | AUC |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['model']} | {r['fidelity']} | {'yes' if r['heavy'] else ''} | {r['instances_asked']}x{r['cores_each']}c {r['memory']} p{r['partitions']} | "
                   f"{r['instances_got']}/{r['instances_asked']} | {r['startup_s']} | {r['load_s']} | {r['fit_s']} | {r['wall_s']} | {r['val_auc']} |")
    mismatched = [r for r in rows if r["instances_got"] != r["instances_asked"]]

    per_min, notes = {}, []
    for m in ("lr", "rf", "gbt"):
        d = [r for r in rows if r["model"] == m and r["fidelity"] == "p100" and not r["heavy"]]
        if not d:
            continue
        fixed = st.mean(r["wall_s"] - r["fit_s"] for r in d)
        fit = st.mean(r["fit_s"] for r in d)
        h = [r for r in rows if r["model"] == m and r["heavy"] and ref(r)]
        dref = [r for r in d if ref(r)]
        factor = 1.0
        if h and dref and m != "lr":
            factor = math.sqrt(h[0]["fit_s"] / max(dref[0]["fit_s"], 1e-6)) * 1.5
        per_min[m] = (fixed + fit * factor) / 60
        notes.append(f"| {m} | {fixed:.0f} | {fit:.0f} | {factor:.2f} | {per_min[m]:.2f} |")

    ratios = {}
    for m in ("rf", "gbt"):
        full = [r for r in rows if r["model"] == m and r["fidelity"] == "p100" and not r["heavy"] and ref(r)]
        for f in ("p10", "p25"):
            cheap = [r for r in rows if r["model"] == m and r["fidelity"] == f and ref(r)]
            if full and cheap:
                ratios.setdefault(f, []).append(cheap[0]["wall_s"] / full[0]["wall_s"])
    r10 = st.mean(ratios.get("p10", [0.35])); r25 = st.mean(ratios.get("p25", [0.5]))

    out += ["", "## Cost model", "", "| model | fixed s/trial | fit s (default) | search-space factor | est. min/trial |", "|---|---|---|---|---|", *notes,
            "", f"Measured wall-time ratio vs 100% data (reference allocation): 10% = {r10:.2f}, 25% = {r25:.2f}.",
            "If these are far above 0.10 / 0.25, fixed startup cost dominates small runs (important for RQ3)."]

    out += ["", "## Updated budget", "", "| plan | runs | compute h | with 30% margin |", "|---|---|---|---|"]
    for name, (models, seeds, B) in PLANS.items():
        models = [m for m in models if m in per_min]
        main_min = sum(seeds * (1 + 3 * B) * per_min[m] for m in models)
        pilot_min = sum(PILOT_CFGS * per_min[m] * (1 + r25 + r10) for m in models)
        rep_min = sum(seeds * 4 * REPEATS * per_min[m] for m in models)
        runs = len(models) * (seeds * (1 + 3 * B) + PILOT_CFGS * 3 + seeds * 4 * REPEATS)
        h = (main_min + pilot_min + rep_min) / 60
        out.append(f"| {name} | {runs:,} | {h:.1f} | {h * MARGIN:.1f} |")
    if mismatched:
        out += ["", f"WARNING: {len(mismatched)} trial(s) got a different executor count than asked."]
    Path(dst).write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main(*sys.argv[1:3])
