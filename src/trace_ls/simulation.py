"""Known-truth experiment: how positional error and reporting bias distort validation.

Synthetic events are drawn on the *real* criteria grid of a run from a known
intensity lambda_i * d_i, where lambda_i = exp(z_i . beta) is the hazard and
d_i = (population_i + 1) ** gamma the reporting effort.  beta and gamma are
calibrated on the run's own catalogue (logistic regression of the events against a
uniform background with log population as an extra covariate), so the experiment
mimics the real data rather than an arbitrary scenario.  Events are then degraded
in two controlled ways:

* positional error - each event receives an accuracy radius drawn from the radii of
  the real catalogue and is reported at an area-uniform random point of its disk;
* reporting bias  - with gamma > 0, events are more likely where people live.

Because lambda is known, the *true* AUC of any map m is available exactly as the
hazard-weighted mean percentile, AUC*(m) = sum_i lambda_i u_i(m) / sum_i lambda_i.
Each validation protocol - reported positions (P1), relocation within the disks (P2),
target-group AUC with a population-weighted background (TG), and the <= 1 km
stratum - is scored by how often it orders pairs of maps as AUC* does, and the
logistic-regression coefficients (which drive LR-derived MCDM weights) are compared
with beta.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .geo import GridIndex, sample_in_disks
from .hashing import sha256_file
from .mcdm import minmax_normalise, percentile_rank, saw, weighted_percentile_rank
from .weights import lr_weights

CRIT = ["slope", "rain_map", "rain_r3max", "landcover", "material", "dist_river"]
DIRS = ["benefit", "benefit", "benefit", "benefit", "benefit", "cost"]
EXPERT_W = [0.27, 0.09, 0.09, 0.18, 0.27, 0.10]
PAIRS = [("SAW-exp", "SAW-lr"), ("SAW-exp", "LR"), ("SAW-lrb", "SAW-lr"), ("LR-B", "LR"),
         ("LR-TG", "LR"), ("TRUE", "LR"), ("SAW-exp", "RAIN")]


def _fit(D, pos, bg, C=1e4):
    X = np.vstack([D[pos], D[bg]])
    y = np.r_[np.ones(len(pos)), np.zeros(len(bg))]
    return LogisticRegression(C=C, max_iter=5000).fit(X, y).coef_[0]


def calibrate(Z, lp, rows, rng, bg_ratio=20):
    """Hazard coefficients (per SD of each criterion) and reporting exponent from a catalogue."""
    bg = rng.choice(Z.shape[0], size=min(bg_ratio * len(rows), Z.shape[0]), replace=False)
    b = _fit(np.column_stack([Z, lp]), rows, bg)
    return b[:-1], float(b[-1])


def _report(grid, x, y, radius_m, rng, max_tries=100):
    """Area-uniform reported position in each disk, re-drawn until it falls in a valid cell."""
    n = len(x)
    rows = -np.ones(n, np.int64)
    xr, yr = np.array(x, float), np.array(y, float)
    todo = np.arange(n)
    for _ in range(max_tries):
        if todo.size == 0:
            break
        rr = radius_m[todo] * np.sqrt(rng.random(todo.size))
        th = rng.random(todo.size) * 2 * np.pi
        xq, yq = x[todo] + rr * np.cos(th), y[todo] + rr * np.sin(th)
        got = grid.rows_at(xq, yq)
        ok = got >= 0
        rows[todo[ok]], xr[todo[ok]], yr[todo[ok]] = got[ok], xq[ok], yq[ok]
        todo = todo[~ok]
    if todo.size:                      # keep the true cell
        rows[todo] = grid.rows_at(x[todo], y[todo])
    return rows, xr, yr


def run_experiment(run_dir: str | Path, out_dir: str | Path, n_events: int | None = None, n_rep: int = 200,
                   n_real: int = 50, bg_ratio: int = 10, seed: int = 20261002, cell_size: float = 500.0,
                   gamma: float | None = None, criteria=None, directions=None, expert_w=None,
                   calib_bg_ratio: int = 20) -> dict:
    """Run the experiment on the files of a run.

    Candidate maps are fitted on one synthetic catalogue and evaluated on an
    independent one of the same size and degradation, so that no model is scored
    on the events it was fitted to.
    """
    run, out = Path(run_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    CRIT = list(criteria or globals()["CRIT"])
    DIRS = list(directions or globals()["DIRS"])
    EXPERT_W = list(expert_w if expert_w is not None else globals()["EXPERT_W"])
    cm = pd.read_csv(run / "criteria_matrix.csv")
    ev = pd.read_csv(run / "events.csv")
    X = cm[CRIT].to_numpy(float)
    Z = (X - X.mean(0)) / X.std(0)
    n = len(cm)
    n_events = int(n_events or len(ev))
    grid = GridIndex(cm.x_m.to_numpy(), cm.y_m.to_numpy(), cell_size)
    x, y = grid.x, grid.y
    radii_km = ev["accuracy_km"].to_numpy(float)
    pop = np.clip(cm["pop"].fillna(0).to_numpy(float), 0, None)
    lp = np.log1p(pop)
    rng = np.random.default_rng(seed)
    beta, gamma_hat = calibrate(Z, lp, ev["row"].to_numpy(), rng, bg_ratio=calib_bg_ratio)
    gamma = gamma_hat if gamma is None else float(gamma)
    eta = Z @ beta
    lam = np.exp(eta - eta.max())
    detect = (pop + 1.0) ** gamma
    tgw = pop + 1.0                                   # evaluation background as in the workflow
    R = minmax_normalise(X, DIRS, 1, 99)
    LPc = np.column_stack([Z, np.full(n, lp.mean())])

    def true_auc(u):
        return float(np.sum(lam * u) / lam.sum())

    fixed_scores = {"TRUE": eta, "SAW-exp": saw(R, EXPERT_W)}
    if "rain_map" in CRIT:                         # a spatially smooth single-criterion map
        fixed_scores["RAIN"] = X[:, CRIT.index("rain_map")]
    fixed = {k: (percentile_rank(v), weighted_percentile_rank(v, tgw)) for k, v in fixed_scores.items()}
    fixed_true = {k: true_auc(u) for k, (u, _) in fixed.items()}
    scen = [("exact, no reporting bias", False, False), ("catalogue radii, no reporting bias", True, False),
            ("exact, reporting bias", False, True), ("catalogue radii, reporting bias", True, True)]
    auc_rows, coef_rows = [], []
    for s_name, perr, bias in scen:
        w_true = lam * (detect if bias else 1.0)
        p_true = w_true / w_true.sum()
        for rep in range(n_rep):
            # two independent catalogues: one to fit the data-driven models, one to evaluate
            both = rng.choice(n, size=2 * n_events, replace=False, p=p_true)
            r_all = (rng.choice(radii_km, size=2 * n_events, replace=True) if perr
                     else np.full(2 * n_events, 0.25))
            if perr:
                rep_all, xa, ya = _report(grid, x[both], y[both], r_all * 1000.0, rng)
            else:
                rep_all, xa, ya = both, x[both], y[both]
            fit_rows = rep_all[:n_events]
            true_rows, rep_rows = both[n_events:], rep_all[n_events:]
            r_km, xr, yr = r_all[n_events:], xa[n_events:], ya[n_events:]
            bg_u = rng.choice(n, size=bg_ratio * n_events, replace=False)
            bg_t = rng.choice(n, size=bg_ratio * n_events, replace=False, p=tgw / tgw.sum())
            b_u = _fit(Z, fit_rows, bg_u, C=1.0)
            b_t = _fit(Z, fit_rows, bg_t, C=1.0)
            b_b = _fit(np.column_stack([Z, lp]), fit_rows, bg_u, C=1.0)
            scores = {"LR": Z @ b_u, "LR-TG": Z @ b_t, "LR-B": LPc @ b_b,
                      "SAW-lr": saw(R, lr_weights(b_u, DIRS)), "SAW-lrb": saw(R, lr_weights(b_b[:-1], DIRS))}
            maps = dict(fixed)
            for k, v in scores.items():
                maps[k] = (percentile_rank(v), weighted_percentile_rank(v, tgw))
            for nm, b in (("LR", b_u), ("LR-TG", b_t), ("LR-B", b_b[:-1])):
                coef_rows.append({"scenario": s_name, "rep": rep, "model": nm,
                                  **{c: float(v) for c, v in zip(CRIT, b)}})
            reloc = (sample_in_disks(grid, xr, yr, r_km * 1000.0, rng, n_real)[0] if perr
                     else np.tile(rep_rows, (n_real, 1)))
            fine = r_km <= 1.0
            for nm, (u, ut) in maps.items():
                auc_rows.append({"scenario": s_name, "rep": rep, "model": nm,
                                 "true": fixed_true[nm] if nm in fixed_true else true_auc(u),
                                 "P1": float(u[rep_rows].mean()), "P2": float(u[reloc].mean()),
                                 "TG_P1": float(ut[rep_rows].mean()), "TG_P2": float(ut[reloc].mean()),
                                 "P1_le1km": float(u[rep_rows[fine]].mean()) if fine.any() else np.nan})
    auc = pd.DataFrame(auc_rows)
    coef = pd.DataFrame(coef_rows)
    kw = dict(index=False, lineterminator="\n")
    auc.to_csv(out / "sim_auc_replicates.csv", float_format="%.6g", **kw)
    coef.to_csv(out / "sim_lr_coefficients.csv", float_format="%.6g", **kw)
    metrics = ["true", "P1", "P2", "TG_P1", "TG_P2", "P1_le1km"]
    summ = auc.groupby(["scenario", "model"])[metrics].mean().reset_index()
    fid = []
    for s_name, *_ in scen:
        A_all = auc[auc.scenario == s_name]
        for a, b in PAIRS:
            if a not in set(A_all.model) or b not in set(A_all.model):
                continue
            A = A_all[A_all.model == a].set_index("rep")
            B = A_all[A_all.model == b].set_index("rep")
            truth = A["true"] > B["true"]
            row = {"scenario": s_name, "model_a": a, "model_b": b, "p_a_better_true": float(truth.mean())}
            for k in metrics[1:]:
                row[f"p_a_better_{k}"] = float((A[k] > B[k]).mean())
                row[f"agree_{k}"] = float(((A[k] > B[k]) == truth).mean())
            fid.append(row)
        # rank fidelity over all maps: Spearman between protocol AUCs and true AUCs, per replicate
        from scipy.stats import spearmanr
        rho = {k: [] for k in metrics[1:]}
        for _, g in A_all.groupby("rep"):
            for k in metrics[1:]:
                if g[k].notna().all():
                    rho[k].append(spearmanr(g["true"], g[k]).statistic)
        fid.append({"scenario": s_name, "model_a": "all maps", "model_b": "(Spearman with true AUC)",
                    **{f"rho_{k}": float(np.nanmean(v)) for k, v in rho.items()}})
    fid = pd.DataFrame(fid)
    stats = []
    for (s_name, nm), g in coef.groupby(["scenario", "model"]):
        for c, bt in zip(CRIT, beta):
            v = g[c].to_numpy()
            stats.append({"scenario": s_name, "model": nm, "criterion": c, "true": float(bt),
                          "mean": float(v.mean()), "lo": float(np.percentile(v, 2.5)),
                          "hi": float(np.percentile(v, 97.5)),
                          "p_wrong_sign": float(np.mean(np.sign(v) != np.sign(bt))) if bt != 0 else np.nan})
    cs = pd.DataFrame(stats)
    summ.to_csv(out / "sim_auc_summary.csv", float_format="%.4f", **kw)
    fid.to_csv(out / "sim_ranking_fidelity.csv", float_format="%.4f", **kw)
    cs.to_csv(out / "sim_lr_coefficients_summary.csv", float_format="%.4f", **kw)
    meta = {"inputs": {f: sha256_file(run / f) for f in ("criteria_matrix.csv", "events.csv")},
            "calibrated_beta_per_sd": dict(zip(CRIT, map(float, beta))), "gamma_hat": gamma_hat,
            "gamma_used": gamma, "expert_weights": dict(zip(CRIT, EXPERT_W)), "n_events": n_events,
            "n_rep": n_rep, "n_real": n_real, "bg_ratio": bg_ratio, "seed": seed,
            "calibration_bg_ratio": calib_bg_ratio,
            "true_auc_fixed_maps": fixed_true,
            "radii_source": "accuracy_km of the run's harmonised events (resampled)"}
    (out / "sim_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    return {"summary": summ, "fidelity": fid, "coef": cs, "meta": meta}
