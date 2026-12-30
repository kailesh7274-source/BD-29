"""BD-29 analysis for RQ1-RQ3. Works on partial results (whatever is in results/trials.jsonl).

    python -m bd29.analysis        -> results/analysis/{summary.json, summary.md, *.csv, *.png}

RQ1  hypervolume (HV) of each run's (AUC, core-seconds) front; best AUC; best AUC under a cost cap;
     paired Wilcoxon signed-rank tests across seeds (per model and pooled) + rank-biserial effect size.
     HV axes: AUC (reference 0.5) and log10 core-seconds normalised per model to [0, 1], reference 1.0
     (= 1.1 x the largest observed core-seconds), so HV lies in [0, 0.5].
RQ2  surrogate random forest on unbiased samples (Random + pilot@100%), SHAP interaction values for
     AUC and log-cost, mean |interaction| matrix, top hyperparameter x resource pairs, Friedman's H.
RQ3  Spearman rho, Kendall tau, top-5 overlap between 10%/25% and 100% rankings; measured cost ratio.
"""
from __future__ import annotations

import itertools
import json
import math
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .harness import RESULTS, load_trials
from .space import HP_SPACE

warnings.filterwarnings("ignore")
OUT = RESULTS / "analysis"
METHODS = ["default", "random", "sequential", "joint_bo"]
LABEL = {"default": "Default", "random": "Random", "sequential": "Sequential", "joint_bo": "Joint BO"}
COLOR = {"default": "#7f7f7f", "random": "#1f77b4", "sequential": "#ff7f0e", "joint_bo": "#2ca02c"}
RES_COLS = ["instances", "cores", "memory_gb", "partitions"]
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


# ------------------------------------------------------------------ data
def frame() -> pd.DataFrame:
    rows = []
    for t in load_trials():
        if not t.get("counted"):
            continue
        r = {k: t.get(k) for k in ("trial_id", "study", "method", "stage", "model", "seed", "fidelity", "status",
                                     "val_auc", "core_seconds", "wall_s", "startup_s", "load_s", "fit_s", "eval_s",
                                     "pilot_idx", "trial_no", "of_method", "ts", "n_train")}
        r.update({f"hp_{k}": v for k, v in (t.get("hp") or {}).items()})
        r.update({k: t["alloc"][k] for k in RES_COLS})
        r["total_cores"] = t["alloc"]["instances"] * t["alloc"]["cores"]
        rows.append(r)
    df = pd.DataFrame(rows)
    if not df.empty:
        df["log_cs"] = np.log10(df["core_seconds"].clip(lower=1))
    return df


# ------------------------------------------------------------------ RQ1
def hypervolume(auc: np.ndarray, cost01: np.ndarray, auc_ref=0.5, cost_ref=1.0) -> float:
    pts = sorted((c, a) for a, c in zip(auc, cost01) if a > auc_ref and c < cost_ref)
    hv, best, prev_c = 0.0, auc_ref, None
    # sweep cost ascending; area of the union of boxes [c, cost_ref] x [auc_ref, a]
    for i, (c, a) in enumerate(pts):
        best = max(best, a)
        nxt = pts[i + 1][0] if i + 1 < len(pts) else cost_ref
        hv += (nxt - c) * (best - auc_ref)
    return hv


def pareto(df: pd.DataFrame) -> pd.DataFrame:
    d = df.sort_values(["core_seconds", "val_auc"], ascending=[True, False])
    keep, best = [], -1
    for i, r in d.iterrows():
        if r.val_auc > best:
            keep.append(i)
            best = r.val_auc
    return d.loc[keep]


def rq1(df: pd.DataFrame) -> dict:
    main = df[df.study.isin(METHODS)]
    if main.empty:
        return {"note": "no main-experiment trials yet"}
    rows = []
    for model, g in main.groupby("model"):
        lo = g.log_cs.min()
        hi = math.log10(1.1 * g.core_seconds.max())
        cap = float(g.core_seconds.median())
        for (method, seed), r in g.groupby(["method", "seed"]):
            c01 = (r.log_cs - lo) / max(hi - lo, 1e-9)
            under = r[r.core_seconds <= cap]
            rows.append({"model": model, "method": method, "seed": int(seed), "n_trials": len(r),
                         "hv": hypervolume(r.val_auc.values, c01.values),
                         "best_auc": r.val_auc.max(),
                         "best_auc_under_cap": under.val_auc.max() if len(under) else np.nan,
                         "cs_of_best": float(r.loc[r.val_auc.idxmax(), "core_seconds"]),
                         "cs_spent": r.core_seconds.sum(), "cap_cs": cap})
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "rq1_runs.csv", index=False)
    agg = runs.groupby(["model", "method"]).agg(
        seeds=("seed", "nunique"), hv_mean=("hv", "mean"), hv_sd=("hv", "std"),
        best_auc_mean=("best_auc", "mean"), best_auc_sd=("best_auc", "std"),
        auc_cap_mean=("best_auc_under_cap", "mean"), cs_best_median=("cs_of_best", "median"),
        cs_spent_mean=("cs_spent", "mean")).reset_index()
    agg.to_csv(OUT / "rq1_summary.csv", index=False)

    tests = []
    full = runs[runs.method != "default"]
    for a, b in [("joint_bo", "sequential"), ("joint_bo", "random"), ("sequential", "random")]:
        for scope, sub in [*((m, full[full.model == m]) for m in sorted(full.model.unique())), ("pooled", full)]:
            for metric in ("hv", "best_auc", "best_auc_under_cap"):
                pa = sub[sub.method == a].set_index(["model", "seed"])[metric]
                pb = sub[sub.method == b].set_index(["model", "seed"])[metric]
                idx = pa.index.intersection(pb.index)
                d = (pa[idx] - pb[idx]).dropna()
                rec = {"a": a, "b": b, "scope": scope, "metric": metric, "n_pairs": len(d),
                       "median_diff": float(d.median()) if len(d) else np.nan,
                       "a_wins": int((d > 0).sum()), "b_wins": int((d < 0).sum())}
                if len(d) >= 2 and (d != 0).any():
                    w = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
                    pos = stats.rankdata(abs(d[d != 0]))
                    rbc = (pos[(d[d != 0] > 0).values].sum() - pos[(d[d != 0] < 0).values].sum()) / pos.sum()
                    rec.update(p_value=float(w.pvalue), rank_biserial=float(rbc))
                else:
                    rec.update(p_value=np.nan, rank_biserial=np.nan)
                tests.append(rec)
    tests = pd.DataFrame(tests)
    tests.to_csv(OUT / "rq1_tests.csv", index=False)

    # figures: Pareto scatter per model (all seeds) + HV bars + convergence
    models = sorted(main.model.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.4), squeeze=False)
    for ax, model in zip(axes[0], models):
        g = main[main.model == model]
        for m in METHODS:
            s = g[g.method == m]
            if s.empty:
                continue
            ax.scatter(s.core_seconds, s.val_auc, s=10 if m != "default" else 40, alpha=0.35 if m != "default" else 1,
                       color=COLOR[m], marker="o" if m != "default" else "*", label=LABEL[m])
            f = pareto(s)
            if m != "default":
                ax.step(f.core_seconds, f.val_auc, where="post", color=COLOR[m], lw=1.6)
        ax.set_xscale("log"); ax.set_xlabel("core-seconds (log)"); ax.set_ylabel("validation AUC")
        ax.set_title(f"{model.upper()}: accuracy vs cost (all seeds)")
        lo = g.val_auc.quantile(0.05)
        ax.set_ylim(max(0.5, lo - 0.01), g.val_auc.max() + 0.005)
    axes[0][0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "fig_rq1_pareto.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(1.6 + 1.6 * len(models), 3.0))
    w = 0.2
    for i, m in enumerate(METHODS):
        s = agg[agg.method == m].set_index("model").reindex(models)
        ax.bar(np.arange(len(models)) + (i - 1.5) * w, s.hv_mean, w, yerr=s.hv_sd.fillna(0), color=COLOR[m],
               label=LABEL[m], capsize=2)
    ax.set_xticks(range(len(models)), [m.upper() for m in models]); ax.set_ylabel("hypervolume (higher = better)")
    ax.legend(frameon=False, fontsize=7, ncol=2); ax.set_title("RQ1: front quality per method (mean ± sd over seeds)")
    fig.tight_layout(); fig.savefig(OUT / "fig_rq1_hypervolume.png"); plt.close(fig)

    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.0), squeeze=False)
    for ax, model in zip(axes[0], models):
        for m in ("random", "sequential", "joint_bo"):
            s = main[(main.model == model) & (main.method == m)]
            if s.empty:
                continue
            curves = []
            for _, r in s.groupby("seed"):
                r = r.sort_values("ts")
                curves.append(np.maximum.accumulate(r.val_auc.values))
            L = min(map(len, curves))
            c = np.mean([x[:L] for x in curves], axis=0)
            ax.plot(np.arange(1, L + 1), c, color=COLOR[m], label=LABEL[m])
        ax.set_xlabel("trial"); ax.set_ylabel("best AUC so far"); ax.set_title(f"{model.upper()}: convergence")
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig_rq1_convergence.png"); plt.close(fig)
    return {"summary": agg.round(5).to_dict("records"), "tests": tests.round(5).to_dict("records")}


# ------------------------------------------------------------------ RQ2
def friedman_h(model, X: pd.DataFrame, j: str, k: str, n: int = 60) -> float:
    Xs = X.sample(min(n, len(X)), random_state=0)
    def pd_fn(cols):
        vals = []
        for _, row in Xs[cols].iterrows():
            Z = Xs.copy()
            for c in cols:
                Z[c] = row[c]
            vals.append(model.predict(Z).mean())
        v = np.array(vals)
        return v - v.mean()
    fjk, fj, fk = pd_fn([j, k]), pd_fn([j]), pd_fn([k])
    den = (fjk ** 2).sum()
    return float(np.sqrt(max(((fjk - fj - fk) ** 2).sum(), 0) / den)) if den > 0 else 0.0


def rq2(df: pd.DataFrame) -> dict:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import cross_val_score
    import shap
    res = {}
    for model in sorted(df.model.unique()):
        d = df[(df.model == model) & ((df.study == "random") | ((df.study == "pilot") & (df.fidelity == "p100")))]
        if len(d) < 15:
            res[model] = {"note": f"only {len(d)} unbiased samples; need >= 15"}
            continue
        hp_cols = [f"hp_{k}" for k in HP_SPACE[model]]
        X = d[hp_cols + RES_COLS].astype(float).rename(columns=lambda c: c.replace("hp_", ""))
        out = {"n_samples": len(d)}
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
        for ax, (target, y) in zip(axes, [("AUC", d.val_auc.values), ("log10 core-seconds", d.log_cs.values)]):
            rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=0).fit(X, y)
            cv = cross_val_score(RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=0), X, y,
                                 cv=min(5, len(d) // 3), scoring="r2").mean()
            iv = shap.TreeExplainer(rf).shap_interaction_values(X)
            M = np.abs(iv).mean(axis=0)
            main_eff = pd.Series(np.diag(M), index=X.columns).sort_values(ascending=False)
            off = M.copy(); np.fill_diagonal(off, 0)
            pairs = sorted(((X.columns[i], X.columns[j], 2 * off[i, j]) for i, j in itertools.combinations(range(len(X.columns)), 2)),
                           key=lambda x: -x[2])
            hp_names = set(HP_SPACE[model])
            cross = [p for p in pairs if (p[0] in hp_names) != (p[1] in hp_names)]
            top = []
            for a, b, v in cross[:4]:
                top.append({"pair": f"{a} x {b}", "shap_interaction": round(float(v), 6), "H": round(friedman_h(rf, X, a, b), 3)})
            out[target] = {"surrogate_cv_r2": round(float(cv), 3),
                           "main_effects": main_eff.round(6).to_dict(),
                           "top_pairs_all": [{"pair": f"{a} x {b}", "shap_interaction": round(float(v), 6)} for a, b, v in pairs[:5]],
                           "top_hp_x_resource": top}
            im = ax.imshow(off, cmap="viridis")
            ax.set_xticks(range(len(X.columns)), X.columns, rotation=60, ha="right", fontsize=7)
            ax.set_yticks(range(len(X.columns)), X.columns, fontsize=7)
            ax.set_title(f"{model.upper()} interactions on {target}\n(mean |SHAP interaction|, surrogate CV R² = {cv:.2f})", fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout(); fig.savefig(OUT / f"fig_rq2_interactions_{model}.png"); plt.close(fig)
        res[model] = out
    return res


# ------------------------------------------------------------------ RQ3
def rq3(df: pd.DataFrame) -> dict:
    p = df[df.study == "pilot"]
    res = {}
    if p.empty:
        return {"note": "no pilot trials yet"}
    models = sorted(p.model.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.4), squeeze=False)
    for ax, model in zip(axes[0], models):
        w = p[p.model == model].pivot_table(index="pilot_idx", columns="fidelity", values="val_auc")
        wall = p[p.model == model].groupby("fidelity").wall_s.mean()
        fit = p[p.model == model].groupby("fidelity").fit_s.mean()
        r = {"n_configs_complete": int(w.dropna().shape[0])}
        for f in ("p10", "p25"):
            if f not in w or "p100" not in w:
                continue
            ww = w[[f, "p100"]].dropna()
            if len(ww) < 4:
                continue
            k = min(5, len(ww) // 2)
            top_lo = set(ww[f].nlargest(k).index); top_hi = set(ww["p100"].nlargest(k).index)
            r[f] = {"n": len(ww), "spearman": round(float(stats.spearmanr(ww[f], ww["p100"])[0]), 3),
                    "spearman_p": float(stats.spearmanr(ww[f], ww["p100"])[1]),
                    "kendall": round(float(stats.kendalltau(ww[f], ww["p100"])[0]), 3),
                    f"top{k}_overlap": round(len(top_lo & top_hi) / k, 2),
                    "wall_ratio_vs_p100": round(float(wall.get(f, np.nan) / wall.get("p100", np.nan)), 3),
                    "fit_ratio_vs_p100": round(float(fit.get(f, np.nan) / fit.get("p100", np.nan)), 3)}
            ax.scatter(ww["p100"], ww[f], s=14, label=f"{f[1:]}% (ρ={r[f]['spearman']:.2f})")
        ax.set_xlabel("AUC with 100% training data"); ax.set_ylabel("AUC with cheap subset")
        ax.set_title(f"{model.upper()}: cheap vs full trials"); ax.legend(frameon=False, fontsize=7)
        res[model] = r
    fig.tight_layout(); fig.savefig(OUT / "fig_rq3_fidelity.png"); plt.close(fig)
    return res


def timing(df: pd.DataFrame) -> dict:
    ok = df[df.status == "ok"]
    if ok.empty:
        return {}
    out = {"trials": int(len(df)), "mean_wall_s_by_model": ok.groupby("model").wall_s.mean().round(1).to_dict(),
           "mean_startup_s": round(float(ok.startup_s.mean()), 1), "mean_load_s": round(float(ok.load_s.mean()), 1),
           "fixed_share_of_wall": round(float(((ok.startup_s + ok.load_s) / ok.wall_s).mean()), 3),
           "timeouts": int((df.status == "timeout").sum()), "out_of_memory": int((df.status == "oom").sum())}
    rep = df[df.study == "repeat"]
    if len(rep):
        cv = rep.groupby(["model", "seed", "of_method"]).wall_s.agg(lambda s: s.std() / s.mean() if len(s) > 1 else np.nan)
        out["repeat_wall_cv_median"] = round(float(cv.median()), 3)
    return out


def clean(o):
    """Make the summary strict JSON: NaN/inf -> null, numpy scalars -> Python."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    return o


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = frame()
    if df.empty:
        print("no trials yet"); return
    df.to_csv(OUT / "trials_clean.csv", index=False)
    summary = {"n_counted_trials": int(len(df)), "timing": timing(df), "rq1": rq1(df), "rq3": rq3(df), "rq2": rq2(df)}
    (OUT / "summary.json").write_text(json.dumps(clean(summary), indent=2, allow_nan=False, default=str))
    print(json.dumps({k: summary[k] for k in ("n_counted_trials", "timing")}, indent=2))
    print(f"analysis written to {OUT}")


if __name__ == "__main__":
    main()
