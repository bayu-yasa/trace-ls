"""Is population a measure of reporting effort?  Tests with independent unit records.

A report-based catalogue samples landslides with intensity mu_i = lambda_i d_i, where
lambda_i is the occurrence intensity (hazard) and d_i the reporting effort.  A
presence-background regression with log(1 + population) as covariate estimates

    log mu_i = z_i . beta + gamma log(1 + pop_i),

but it cannot tell whether the population gradient gamma is reporting effort or a
genuine (e.g. anthropogenic) landslide control.  TRACE-LS treats the split as a
parameter: a share ``s`` of the gradient is reporting effort and ``1 - s`` belongs to
occurrence,

    lambda_i(s) = exp(z_i . beta + (1 - s) gamma log(1 + pop_i)),
    d_i(s)      = (1 + pop_i) ** (s gamma),

so that mu_i = lambda_i(s) d_i(s) for every s.  Independent records that do not pass
through the catalogue's reporting process (here administrative village records,
counted per regency) follow lambda(s) up to a constant; ``s`` is therefore estimated
by the profile likelihood of the unit counts, log D_u = a + log sum_{i in u}
lambda_i(s) + e_u with Gaussian e_u.  ``s = 1`` means that the whole population
gradient of the catalogue is absent from the independent records (pure reporting
effort); ``s = 0`` that the records share it fully (genuine control, or exposure
common to both record types).

The module also
* scores every configuration by its agreement with the independent records beyond
  exposure (partial correlation of the unit mean percentile with the log density of
  recorded events, given log population density) and relates that agreement to the
  conventional and target-group AUC of the configurations;
* sweeps the attribution share: effort-adjusted AUC with background weights
  (1 + pop) ** (s gamma) and a bias-controlled map that keeps the share 1 - s of the
  population effect (LR-B(s)), with two-stage intervals of key paired differences;
* contrasts the population gradient of fatal and non-fatal events (a catalogue-internal
  check: reporting effort predicts a steeper gradient for non-fatal events, exposure
  the opposite).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .simulation import _fit


# ---------------------------------------------------------------- unit aggregation
class UnitAggregator:
    """Sum cell values per administrative unit for a fixed list of unit codes."""

    def __init__(self, cell_codes, units):
        codes = pd.to_numeric(pd.Series(cell_codes), errors="coerce").to_numpy()
        self.units = np.asarray(units, float)
        pos = {u: j for j, u in enumerate(self.units)}
        self.idx = np.array([pos.get(c, -1) for c in codes], np.int64)
        self.ok = self.idx >= 0

    def sum(self, v):
        return np.bincount(self.idx[self.ok], weights=np.asarray(v, float)[self.ok],
                           minlength=self.units.size)

    def mean(self, v):
        n = np.bincount(self.idx[self.ok], minlength=self.units.size)
        return self.sum(v) / np.maximum(n, 1)


def _resid(a, b):
    A = np.column_stack([np.ones(len(b)), b])
    return a - A @ np.linalg.lstsq(A, a, rcond=None)[0]


def _partial_r(x, y, z):
    return float(np.corrcoef(_resid(x, z), _resid(y, z))[0, 1])


# ---------------------------------------------------------------- attribution share
def profile_share(eta0, lp, gamma, agg: UnitAggregator, D, s_grid, keep=None):
    """Profile log-likelihood of the attribution share ``s`` given unit counts ``D``."""
    keep = np.arange(len(D)) if keep is None else np.asarray(keep)
    y = np.log(np.asarray(D, float)[keep])
    ll = np.empty(len(s_grid))
    rss_all = np.empty(len(s_grid))
    for t, s in enumerate(s_grid):
        e = eta0 + (1.0 - s) * gamma * lp
        lam = np.exp(e - e.max())
        r = y - np.log(agg.sum(lam)[keep])
        rss = float(np.sum((r - r.mean()) ** 2))
        rss_all[t] = rss
        ll[t] = -0.5 * y.size * np.log(rss / y.size)
    i = int(np.argmax(ll))
    inside = np.asarray(s_grid)[ll >= ll[i] - 1.920729]          # chi2(1) 95% / 2
    sigma = float(np.sqrt(rss_all[i] / max(y.size - 2, 1)))
    return {"s_hat": float(s_grid[i]), "ci": [float(inside.min()), float(inside.max())],
            "sigma_log": sigma, "loglik": ll, "s_grid": np.asarray(s_grid, float)}


def attribution_share(Z, lp, rows, beta, gamma, agg, D, rng, s_grid=None, n_boot=200,
                      bg_ratio=100, block_m=25000.0, xy=None):
    """Estimate s with profile CI, leave-one-unit-out values and a two-stage bootstrap
    (spatial-block bootstrap of the catalogue with refitted beta and gamma x resampled
    units)."""
    s_grid = np.round(np.arange(-1.0, 2.0 + 1e-9, 0.01), 4) if s_grid is None else np.asarray(s_grid)
    eta0 = Z @ beta
    prof = profile_share(eta0, lp, gamma, agg, D, s_grid)
    loo = []
    for j in range(len(D)):
        keep = np.flatnonzero(np.arange(len(D)) != j)
        r = profile_share(eta0, lp, gamma, agg, D, s_grid, keep)
        loo.append({"left_out": j, "s_hat": r["s_hat"], "ci_lo": r["ci"][0], "ci_hi": r["ci"][1]})
    boot = []
    if n_boot and xy is not None:
        bx = np.floor(np.asarray(xy[0])[rows] / block_m).astype(np.int64)
        by = np.floor(np.asarray(xy[1])[rows] / block_m).astype(np.int64)
        blk = np.unique(np.column_stack([bx, by]), axis=0, return_inverse=True)[1].ravel()
        ub = np.unique(blk)
        coarse = np.round(np.arange(-1.0, 2.5 + 1e-9, 0.02), 4)
        n = Z.shape[0]
        D_all = np.asarray(D, float)
        for _ in range(int(n_boot)):
            bs = rng.choice(ub, size=ub.size, replace=True)
            rw = np.concatenate([rows[blk == b] for b in bs])
            bg = rng.choice(n, size=min(bg_ratio * len(rw), n), replace=False)
            b = _fit(np.column_stack([Z, lp]), rw, bg)
            ui = rng.integers(0, len(D_all), len(D_all))
            r = profile_share(Z @ b[:-1], lp, float(b[-1]), agg, D_all, coarse, ui)
            boot.append({"s_hat": r["s_hat"], "gamma": float(b[-1])})
    boot = pd.DataFrame(boot)
    res = {"s_hat": prof["s_hat"], "ci_profile": prof["ci"], "sigma_log": prof["sigma_log"],
           "gamma": float(gamma), "loo": pd.DataFrame(loo),
           "profile": pd.DataFrame({"s": prof["s_grid"], "loglik": prof["loglik"] - prof["loglik"].max()}),
           "bootstrap": boot}
    if len(boot):
        res["ci_bootstrap"] = [float(np.percentile(boot["s_hat"], 2.5)), float(np.percentile(boot["s_hat"], 97.5))]
        res["bootstrap_mean"] = float(boot["s_hat"].mean())
    # fitted unit counts for s = 0, s_hat and 1 (figure)
    pred = {}
    y = np.log(np.asarray(D, float))
    for lab, s in (("s0", 0.0), ("s_hat", prof["s_hat"]), ("s1", 1.0)):
        e = eta0 + (1.0 - s) * gamma * lp
        lh = np.log(agg.sum(np.exp(e - e.max())))
        pred[lab] = lh - lh.mean() + y.mean()
        res[f"r2_log_{lab}"] = float(1 - np.sum((y - pred[lab]) ** 2) / np.sum((y - y.mean()) ** 2))
    res["predicted_log_counts"] = pd.DataFrame({"unit": agg.units, "log_D": y, **pred})
    return res


# ---------------------------------------------------------------- catalogue-internal check
def severity_contrast(Z, lp, rows, fatal, rng, n_boot=200, bg_ratio=50, block_m=25000.0, xy=None):
    """Population gradient of non-fatal minus fatal events (block bootstrap)."""
    n = Z.shape[0]
    D = np.column_stack([Z, lp])

    def gam(rw):
        bg = rng.choice(n, size=min(bg_ratio * len(rw), n), replace=False)
        return float(_fit(D, rw, bg)[-1])
    fatal = np.asarray(fatal, bool)
    out = {"n_fatal": int(fatal.sum()), "n_nonfatal": int((~fatal).sum()),
           "gamma_fatal": gam(rows[fatal]), "gamma_nonfatal": gam(rows[~fatal])}
    bx = np.floor(np.asarray(xy[0])[rows] / block_m).astype(np.int64)
    by = np.floor(np.asarray(xy[1])[rows] / block_m).astype(np.int64)
    blk = np.unique(np.column_stack([bx, by]), axis=0, return_inverse=True)[1].ravel()
    ub = np.unique(blk)
    d = []
    for _ in range(int(n_boot)):
        bs = rng.choice(ub, size=ub.size, replace=True)
        idx = np.concatenate([np.flatnonzero(blk == b) for b in bs])
        f = fatal[idx]
        if f.sum() < 10 or (~f).sum() < 10:
            continue
        d.append(gam(rows[idx][~f]) - gam(rows[idx][f]))
    d = np.asarray(d)
    out.update({"diff_nonfatal_minus_fatal": out["gamma_nonfatal"] - out["gamma_fatal"],
                "diff_ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                "p_diff_positive": float((d > 0).mean()), "n_boot_used": int(d.size)})
    return out


# ---------------------------------------------------------------- independent-record agreement
def external_agreement(maps: dict, agg: UnitAggregator, D, area, pop_units, summary: pd.DataFrame,
                       rng, n_boot=1000, sweep_auc: dict | None = None):
    """Agreement of every configuration with independent unit records, beyond exposure.

    For each configuration: Spearman correlation of the unit mean percentile with the log
    density of recorded events, and the partial correlation given log population density.
    Across configurations, the Spearman correlation between this agreement and the
    conventional / target-group AUC tells which validation protocol ranks the
    configurations as the independent records do (bootstrap over units).
    """
    y = np.log(np.asarray(D, float) / np.asarray(area, float))
    z = np.log(np.asarray(pop_units, float) / np.asarray(area, float))
    names = [m for m in summary["model"] if m in maps]
    H = {m: agg.mean(maps[m]) for m in names}
    rows = []
    for m in names:
        rows.append({"model": m, "spearman_log_density": float(spearmanr(H[m], y).statistic),
                     "partial_r_log_density": _partial_r(H[m], y, z)})
    t = pd.DataFrame(rows).merge(summary[["model", "auc_P2_mean", "auc_TG_P2_mean"]], on="model")
    proto = {"conventional": t["auc_P2_mean"].to_numpy(), "target_group": t["auc_TG_P2_mean"].to_numpy()}
    for k, v in (sweep_auc or {}).items():
        proto[k] = np.array([v.get(m, np.nan) for m in t["model"]])
    agree = {}
    for meas in ("partial_r_log_density", "spearman_log_density"):
        a = t[meas].to_numpy()
        agree[meas] = {k: float(spearmanr(a, v, nan_policy="omit").statistic) for k, v in proto.items()}
    boots = {meas: {k: [] for k in proto} for meas in agree}
    nu = len(y)
    for _ in range(int(n_boot)):
        i = rng.integers(0, nu, nu)
        if np.unique(i).size < 6:
            continue
        pr = np.array([_partial_r(H[m][i], y[i], z[i]) for m in t["model"]])
        sr = np.array([spearmanr(H[m][i], y[i]).statistic for m in t["model"]])
        for meas, a in (("partial_r_log_density", pr), ("spearman_log_density", sr)):
            for k, v in proto.items():
                boots[meas][k].append(spearmanr(a, v, nan_policy="omit").statistic)
    ci = {meas: {k: [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]
                 for k, b in d.items()} for meas, d in boots.items()}
    # mechanism: how strongly does each map track population?
    return {"table": t, "agreement_spearman_across_configurations": agree, "ci": ci,
            "n_units": int(nu)}


def map_population_correlation(maps: dict, lp, names):
    """Spearman correlation of every full-fit map with log(1 + population) over cells."""
    rng = np.random.default_rng(0)
    sub = rng.choice(len(lp), size=min(len(lp), 40000), replace=False)
    return {m: float(spearmanr(np.asarray(maps[m])[sub], lp[sub]).statistic) for m in names if m in maps}


# ---------------------------------------------------------------- attribution sweep
def share_sweep(rankers: dict, fold_scores_lrb, bias_coefs, lp, pop, gamma, s_values, ev_fold, mc_rows,
                blocks, rng, pairs, cell_fold, n_boot=500, models=None):
    """Effort-adjusted P2 AUC of the configurations as a function of the attribution share.

    Background weights are (1 + pop) ** (s gamma); LR-B(s) adds (1 - s) times the
    fold's population coefficient back to the bias-controlled map.
    """
    from .validation import FoldRanker, two_stage
    names = list(models or rankers)
    lohi = {m: rankers[m].index(ev_fold, mc_rows) for m in names}
    lpc = lp - lp.mean()
    rows_auc, rows_pair, wide = [], [], {}
    for s in s_values:
        w = (np.clip(np.nan_to_num(pop), 0, None) + 1.0) ** (float(s) * gamma)
        vals = {m: rankers[m].pct(ev_fold, *lohi[m], weights=w) for m in names}
        fs = [fold_scores_lrb[f] + (1.0 - s) * bias_coefs[f] * lpc for f in range(len(fold_scores_lrb))]
        rk = FoldRanker(fs, cell_fold)
        vals["LR-B(s)"] = rk.pct(ev_fold, *rk.index(ev_fold, mc_rows), weights=w)
        nm_all = names + ["LR-B(s)"]
        for m in nm_all:
            a = np.nanmean(vals[m], axis=1)
            rows_auc.append({"s": float(s), "exponent": float(s) * gamma, "model": m,
                             "auc_P2_mean": float(a.mean())})
            wide.setdefault(float(s), {})[m] = float(a.mean())
        need = sorted({x for p in pairs for x in p if x in nm_all})
        _, tp = two_stage(None, blocks, rng, n_boot, [p for p in pairs if p[0] in need and p[1] in need],
                          need, mc_vals={m: vals[m] for m in need})
        tp.insert(0, "s", float(s))
        rows_pair.append(tp)
    aucs = pd.DataFrame(rows_auc)
    pt = pd.concat(rows_pair, ignore_index=True)
    breakeven = {}
    for (a, b), g in pt.groupby(["model_a", "model_b"]):
        g = g.sort_values("s")
        d = g["delta_mean"].to_numpy()
        ss = g["s"].to_numpy()
        cross = [float(ss[i] - d[i] * (ss[i + 1] - ss[i]) / (d[i + 1] - d[i]))
                 for i in range(len(d) - 1) if np.sign(d[i]) != np.sign(d[i + 1]) and d[i + 1] != d[i]]
        breakeven[f"{a} vs {b}"] = cross
    return aucs, pt, breakeven, wide


# ---------------------------------------------------------------- bias of the estimator
def calibration_curve(Z, lp, beta, gamma, agg: UnitAggregator, D_total, sigma_log, radii_km, grid, rng,
                      s_values=(0.0, 0.25, 0.5, 0.75, 1.0), n_rep=60, bg_ratio=100):
    """Sampling distribution of s_hat for known shares s (parametric bootstrap).

    Catalogues of the real size are drawn from lambda(s) d(s) with the fitted beta and
    gamma, degraded by positional errors resampled from the real radii, and refitted;
    synthetic unit records are drawn around lambda(s) with the residual dispersion of
    the real records.  Positional error attenuates the fitted coefficients, which biases
    s_hat; the mean curve s -> E[s_hat] is used to calibrate the real estimate.
    """
    from .simulation import _report
    n = Z.shape[0]
    n_ev = len(radii_km)
    lin = Z @ np.asarray(beta, float)
    coarse = np.round(np.arange(-1.0, 3.0 + 1e-9, 0.02), 4)
    rows = []
    for s in s_values:
        eta = lin + (1.0 - s) * gamma * lp
        pc = np.exp(eta + s * gamma * lp - np.max(eta + s * gamma * lp))
        pc /= pc.sum()
        lam = np.exp(eta - eta.max())
        for rep in range(int(n_rep)):
            cells = rng.choice(n, size=n_ev, replace=False, p=pc)
            r = rng.choice(radii_km, size=n_ev, replace=True)
            rep_rows, _, _ = _report(grid, grid.x[cells], grid.y[cells], r * 1000.0, rng)
            bg = rng.choice(n, size=min(bg_ratio * n_ev, n), replace=False)
            b = _fit(np.column_stack([Z, lp]), rep_rows, bg)
            V = agg.sum(lam) * np.exp(rng.normal(0.0, sigma_log, agg.units.size))
            Dsyn = np.maximum(rng.poisson(D_total * V / V.sum()).astype(float), 1.0)
            ps = profile_share(Z @ b[:-1], lp, float(b[-1]), agg, Dsyn, coarse)
            rows.append({"s_true": float(s), "rep": rep, "s_hat": ps["s_hat"], "gamma_hat": float(b[-1])})
    t = pd.DataFrame(rows)
    curve = t.groupby("s_true").agg(s_hat_mean=("s_hat", "mean"), s_hat_sd=("s_hat", "std"),
                                    s_hat_lo=("s_hat", lambda v: np.percentile(v, 2.5)),
                                    s_hat_hi=("s_hat", lambda v: np.percentile(v, 97.5)),
                                    gamma_hat_mean=("gamma_hat", "mean")).reset_index()
    return t, curve


def calibrate_share(s_hat, curve: pd.DataFrame):
    """Invert the mean calibration curve (linear interpolation, linear extrapolation)."""
    m = curve["s_hat_mean"].to_numpy(float)
    s = curve["s_true"].to_numpy(float)
    o = np.argsort(m)
    m, s = m[o], s[o]

    def inv(v):
        v = float(v)
        if v <= m[0]:
            return float(s[0] + (v - m[0]) * (s[1] - s[0]) / (m[1] - m[0]))
        if v >= m[-1]:
            return float(s[-1] + (v - m[-1]) * (s[-1] - s[-2]) / (m[-1] - m[-2]))
        return float(np.interp(v, m, s))
    if np.ndim(s_hat):
        return np.array([inv(v) for v in np.ravel(s_hat)]).reshape(np.shape(s_hat))
    return inv(s_hat)


def em_corrected_share(Z, lp, events, grid, agg, D, s_grid=None, bg_ratio=100, rng=None, C=1e4):
    """Attribution profile with location-error-EM coefficients (attenuation-corrected)."""
    from .positional import disk_candidates, fit_em
    rows = events["row"].to_numpy()
    rad = events["accuracy_km"].to_numpy(float) * 1000.0
    ptr, idx = disk_candidates(grid, events["x_m"].to_numpy(float), events["y_m"].to_numpy(float), rad, rows)
    bg = rng.choice(Z.shape[0], size=min(bg_ratio * len(rows), Z.shape[0]), replace=False)
    D_design = np.column_stack([Z, lp])
    m, info = fit_em(D_design, ptr, idx, bg, C=C, balanced=False, standardise=False)
    b = np.asarray(m.b, float)
    s_grid = np.round(np.arange(-1.0, 2.0 + 1e-9, 0.01), 4) if s_grid is None else s_grid
    ps = profile_share(Z @ b[:-1], lp, float(b[-1]), agg, D, s_grid)
    return {"s_hat": ps["s_hat"], "ci_profile": ps["ci"], "gamma_em": float(b[-1]),
            "beta_em_per_sd": b[:-1].tolist(), "em_iterations": info.get("iterations"),
            "em_converged": info.get("converged")}
