"""Known-truth experiments whose data-generating processes the candidate models do not share.

The first known-truth experiment (``simulation.py``) draws catalogues from the same
log-linear intensity and population-power reporting effort that LR-B and the
target-group background assume, so it cannot show what happens when those
assumptions are wrong.  This module tests the whole validation protocol on seven
processes, most of which no candidate model can represent:

G0  reporting      hazard exp(z.beta), effort (1 + pop)^gamma (the earlier design)
G1  nonlinear      threshold/interaction hazard outside the linear predictor family
G2  effort         effort from distance to the media hubs and built-up land, not population
G3  anthropogenic  population raises occurrence (gamma), no reporting bias
G4  mixed          a share s of the gradient is reporting effort, 1 - s occurrence
G5  latent field   G0 plus an unmodelled Gaussian random field (length 10 km)
G6  exposure       G0, but the independent village records also depend on population

Every replicate draws a fitting and an independent evaluation catalogue of the real
size with positional errors resampled from the real radii, and synthetic village
records per unit (Poisson-lognormal around the occurrence intensity, with the
residual dispersion of the real records).  The attribution share s is then
estimated from the synthetic records exactly as for the real data (``effort.py``),
and the candidate maps are scored by four protocols: conventional AUC (uniform
background), target-group AUC with exponent 1, effort-adjusted AUC with the
estimated exponent s_hat * gamma_hat, and - for reference only - the true effort.
Because the hazard is known, every map's true AUC is exact, and each protocol is
judged by its rank correlation with the true AUCs, by how often it orders key pairs
correctly and by the regret of selecting the map it ranks first.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .effort import UnitAggregator, calibrate_share, profile_share
from .geo import GridIndex, lonlat_to_utm, sample_in_disks
from .mcdm import minmax_normalise, saw
from .simulation import _fit, _report
from .weights import lr_weights

DGPS = ["G0", "G1", "G2", "G3", "G4", "G5", "G6"]
DGP_LABELS = {"G0": "reporting effort = population (earlier design)",
              "G1": "nonlinear hazard",
              "G2": "reporting effort not population",
              "G3": "anthropogenic hazard, no reporting bias",
              "G4": "mixed: share s of the gradient is reporting",
              "G5": "unmodelled latent field",
              "G6": "village records also exposure-dependent"}
PROTOCOLS = ["CONV", "TG1", "TGs", "TGtrue"]
PAIRS = [("LR-B", "LR"), ("PROM-exp", "LR"), ("ENS-2", "LR"), ("LR-B(s)", "LR-B"), ("SAW-lrb", "SAW-lr")]


def _pcts(score, weights):
    """Province-wide mid-rank percentiles of ``score`` under several weightings."""
    score = np.asarray(score, float)
    order = np.argsort(score, kind="stable")
    s = score[order]
    start = np.r_[True, s[1:] != s[:-1]]
    grp = np.cumsum(start) - 1
    out = []
    for w in weights:
        ws = np.asarray(w, float)[order]
        Wg = np.bincount(grp, weights=ws)
        pg = (np.cumsum(Wg) - 0.5 * Wg) / Wg.sum()
        u = np.empty_like(score)
        u[order] = pg[grp]
        out.append(u)
    return out


def _std(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / v.std()


def _sig(v):
    return 1.0 / (1.0 + np.exp(-v))


def nonlinear_hazard(X, ids):
    """A threshold-interaction hazard (G1) on the raw criteria; returned standardised.

    Steep slopes (logistic threshold at the 75th percentile of slope) dominate;
    rainfall acts only on steep slopes; weak lithology and non-forest land cover raise
    the hazard of steep cells; proximity to streams adds a little.  No candidate model
    is linear in these terms.
    """
    c = {k: X[:, j] for j, k in enumerate(ids)}
    sl = c["slope"]
    s0, s50, s90 = np.percentile(sl, [75, 50, 90])
    steep = _sig((sl - s0) / max((s90 - s50) / 4.0, 1e-6))
    f = 2.0 * steep + 1.0 * steep * _std(c["rain_map"])
    if "material" in c:
        f += 0.6 * (c["material"] >= 2.5) + 0.3 * ((c["material"] >= 1.5) & (c["material"] < 2.5))
    if "landcover" in c:
        f += 0.5 * steep * (c["landcover"] >= 2.5)
    if "dist_river" in c:
        f -= 0.4 * _std(c["dist_river"])
    return _std(f)


def access_effort(x, y, builtup, hubs_lonlat, grid: GridIndex, zone=48, south=True):
    """Reporting effort index (G2): proximity to media hubs and built-up surroundings."""
    hx, hy = lonlat_to_utm([h[0] for h in hubs_lonlat], [h[1] for h in hubs_lonlat], zone, south)
    d = np.min(np.hypot(x[:, None] - np.asarray(hx)[None, :], y[:, None] - np.asarray(hy)[None, :]), axis=1)
    acc = -np.log1p(d / 10000.0)
    u = grid.focal_mean(np.nan_to_num(np.asarray(builtup, float)), 5000.0)
    return _std(0.6 * _std(acc) + 0.4 * _std(np.nan_to_num(u)))


def latent_field(x, y, rng, length_m=10000.0, n_feat=400):
    """Gaussian random field with squared-exponential covariance (random Fourier features)."""
    om = rng.normal(0.0, 1.0 / length_m, size=(n_feat, 2))
    b = rng.uniform(0, 2 * np.pi, n_feat)
    f = np.sqrt(2.0 / n_feat) * np.cos(np.column_stack([x, y]) @ om.T + b).sum(axis=1)
    return _std(f)


def run_family(cm: pd.DataFrame, events: pd.DataFrame, ids, directions, expert_w, beta, gamma,
               s_obs, sigma_log, units, D_total, prom_exp_pct, out_dir, n_rep=200, n_real=20,
               bg_ratio=10, calib_bg_ratio=30, seed=20261127, cell_size=500.0,
               hubs_lonlat=((106.8272, -6.1754), (107.6191, -6.9175)), field_sd=0.75,
               field_length_m=10000.0, dgps=None, zone=48, south=True, curve=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    X = cm[list(ids)].to_numpy(float)
    Z = (X - X.mean(0)) / X.std(0)
    n = len(cm)
    pop = np.clip(cm["pop"].fillna(0).to_numpy(float), 0, None)
    lp = np.log1p(pop)
    grid = GridIndex(cm["x_m"].to_numpy(), cm["y_m"].to_numpy(), cell_size)
    x, y = grid.x, grid.y
    radii = events["accuracy_km"].to_numpy(float)
    n_ev = len(events)
    agg = UnitAggregator(cm["adm2_code"].to_numpy(), units)
    R = minmax_normalise(X, directions, 1, 99)
    beta = np.asarray(beta, float)
    lin = Z @ beta
    sd_lin = float(lin.std())
    g_lp = gamma * lp
    eta_nl = nonlinear_hazard(X, list(ids)) * sd_lin
    builtup = cm["builtup"].to_numpy(float) if "builtup" in cm else np.zeros(n)
    acc = access_effort(x, y, builtup, hubs_lonlat, grid, zone, south) * float(g_lp.std())
    s_grid = np.round(np.arange(-1.0, 2.5 + 1e-9, 0.05), 4)
    fixed_scores = {"SAW-exp": saw(R, expert_w), "PROM-exp": np.asarray(prom_exp_pct, float)}
    if "rain_map" in ids:
        fixed_scores["RAIN"] = X[:, list(ids).index("rain_map")]
    ones = np.ones(n)
    w_tg1 = pop + 1.0
    rows_auc, rows_rep = [], []
    dgps = list(dgps or DGPS)
    meta_dgp = {}
    for g in dgps:
        if g == "G0":
            eta, le, lv, s_true = lin, g_lp, 0.0, 1.0
        elif g == "G1":
            eta, le, lv, s_true = eta_nl, g_lp, 0.0, 1.0
        elif g == "G2":
            eta, le, lv, s_true = lin, acc, 0.0, np.nan
        elif g == "G3":
            eta, le, lv, s_true = lin + g_lp, 0.0 * lp, 0.0, 0.0
        elif g == "G4":
            eta, le, lv, s_true = lin + (1 - s_obs) * g_lp, s_obs * g_lp, 0.0, float(s_obs)
        elif g == "G5":
            eta, le, lv, s_true = lin, g_lp, 0.0, 1.0
        elif g == "G6":
            eta, le, lv, s_true = lin, g_lp, (1 - s_obs) * g_lp, 1.0
        else:
            raise ValueError(g)
        meta_dgp[g] = {"label": DGP_LABELS[g], "s_true": None if np.isnan(s_true) else s_true,
                       "corr_log_effort_log_pop": float(np.corrcoef(le, lp)[0, 1]) if np.std(le) > 0 else 0.0}
        fixed_pct = {k: _pcts(v, [ones])[0] for k, v in fixed_scores.items()}
        for rep in range(n_rep):
            eta_r = eta + (field_sd * latent_field(x, y, rng, field_length_m) if g == "G5" else 0.0)
            lam = np.exp(eta_r - eta_r.max())
            pc = lam * np.exp(le - np.max(le))
            pc /= pc.sum()
            both = rng.choice(n, size=2 * n_ev, replace=False, p=pc)
            r_all = rng.choice(radii, size=2 * n_ev, replace=True)
            rep_all, xa, ya = _report(grid, x[both], y[both], r_all * 1000.0, rng)
            fit_rows = rep_all[:n_ev]
            ev_rows, r_km = rep_all[n_ev:], r_all[n_ev:]
            xr, yr = xa[n_ev:], ya[n_ev:]
            bg_u = rng.choice(n, size=min(bg_ratio * n_ev, n), replace=False)
            bg_t = rng.choice(n, size=min(bg_ratio * n_ev, n), replace=False, p=w_tg1 / w_tg1.sum())
            b_u = _fit(Z, fit_rows, bg_u, C=1.0)
            b_t = _fit(Z, fit_rows, bg_t, C=1.0)
            b_b = _fit(np.column_stack([Z, lp]), fit_rows, bg_u, C=1.0)
            bg_c = rng.choice(n, size=min(calib_bg_ratio * n_ev, n), replace=False)
            b_c = _fit(np.column_stack([Z, lp]), fit_rows, bg_c)            # calibration (C = 1e4)
            # synthetic independent records per unit: Poisson-lognormal around occurrence
            V = agg.sum(np.exp(eta_r - eta_r.max() + lv))
            V = V * np.exp(rng.normal(0.0, sigma_log, V.size))
            Dsyn = rng.poisson(D_total * V / V.sum()).astype(float)
            Dsyn = np.maximum(Dsyn, 1.0)
            ps = profile_share(Z @ b_c[:-1], lp, float(b_c[-1]), agg, Dsyn, s_grid)
            s_raw = float(ps["s_hat"])
            s_cal = float(calibrate_share(s_raw, curve)) if curve is not None else s_raw
            s_hat = float(np.clip(s_cal, 0.0, 1.0))
            g_hat = float(b_c[-1])
            scores = {"TRUE": eta_r, "LR": Z @ b_u, "LR-TG": Z @ b_t, "LR-B": Z @ b_b[:-1],
                      "LR-B(s)": Z @ b_b[:-1] + (1.0 - s_hat) * b_b[-1] * lp,
                      "SAW-lr": saw(R, lr_weights(b_u, directions)),
                      "SAW-lrb": saw(R, lr_weights(b_b[:-1], directions))}
            w_s = (pop + 1.0) ** (s_hat * max(g_hat, 0.0))
            w_true = np.exp(le - np.max(le))
            wl = [ones, w_tg1, w_s, w_true]
            P = {}
            for k, v in scores.items():
                P[k] = _pcts(v, wl)
            for k, u in fixed_pct.items():
                P[k] = [u] + _pcts(fixed_scores[k], wl[1:])
            P["ENS-2"] = _pcts(_pcts(0.5 * (P["PROM-exp"][0] + P["LR-B"][0]), [ones])[0], wl)
            reloc = sample_in_disks(grid, xr, yr, r_km * 1000.0, rng, n_real)[0]
            for k, plist in P.items():
                u = plist[0]
                rows_auc.append({"dgp": g, "rep": rep, "model": k,
                                 "true": float(np.sum(lam * u) / lam.sum()),
                                 **{pr: float(plist[j][reloc].mean()) for j, pr in enumerate(PROTOCOLS)}})
            rows_rep.append({"dgp": g, "rep": rep, "s_hat_raw": s_raw, "s_hat": s_cal, "s_used": s_hat,
                             "gamma_hat": g_hat,
                             **{f"LR_{c}": float(v) for c, v in zip(ids, b_u)},
                             **{f"LRB_{c}": float(v) for c, v in zip(ids, b_b[:-1])}})
    auc = pd.DataFrame(rows_auc)
    reps = pd.DataFrame(rows_rep)
    kw = dict(index=False, lineterminator="\n")
    auc.to_csv(out / "misspec_auc_replicates.csv", float_format="%.6g", **kw)
    reps.to_csv(out / "misspec_replicates.csv", float_format="%.6g", **kw)
    summ = summarise(auc, reps, meta_dgp)
    for k, v in summ.items():
        v.to_csv(out / f"misspec_{k}.csv", float_format="%.4f", **kw)
    meta = {"dgps": meta_dgp, "n_rep": n_rep, "n_real": n_real, "bg_ratio": bg_ratio,
            "calibration_bg_ratio": calib_bg_ratio, "seed": seed, "s_obs": float(s_obs),
            "sigma_log": float(sigma_log), "gamma": float(gamma), "beta_per_sd": list(map(float, beta)),
            "field_sd": field_sd, "field_length_m": field_length_m, "hubs_lonlat": [list(h) for h in hubs_lonlat],
            "protocols": {"CONV": "uniform background", "TG1": "background (1 + pop)^1",
                          "TGs": "background (1 + pop)^(s_hat gamma_hat), s_hat from synthetic village records",
                          "TGtrue": "background proportional to the true reporting effort (reference only)"}}
    (out / "misspec_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    return {"summary": summ, "meta": meta}


def summarise(auc: pd.DataFrame, reps: pd.DataFrame, meta_dgp: dict) -> dict:
    fid, pairs, regret, maps = [], [], [], []
    non_oracle = [m for m in auc["model"].unique() if m != "TRUE"]
    for g, A in auc.groupby("dgp", sort=False):
        rho = {p: [] for p in PROTOCOLS}
        reg = {p: [] for p in PROTOCOLS}
        for _, a in A.groupby("rep"):
            for p in PROTOCOLS:
                rho[p].append(spearmanr(a["true"], a[p]).statistic)
            b = a[a["model"].isin(non_oracle)]
            best_true = b["true"].max()
            for p in PROTOCOLS:
                reg[p].append(best_true - b.loc[b[p].idxmax(), "true"])
        fid.append({"dgp": g, **{f"rho_{p}": float(np.nanmean(v)) for p, v in rho.items()},
                    **{f"rho_{p}_lo": float(np.nanpercentile(v, 2.5)) for p, v in rho.items()},
                    **{f"rho_{p}_hi": float(np.nanpercentile(v, 97.5)) for p, v in rho.items()}})
        regret.append({"dgp": g, **{f"regret_{p}": float(np.mean(v)) for p, v in reg.items()}})
        W = A.pivot(index="rep", columns="model")
        for a_, b_ in PAIRS:
            if a_ not in A["model"].values or b_ not in A["model"].values:
                continue
            truth = W["true"][a_] > W["true"][b_]
            row = {"dgp": g, "model_a": a_, "model_b": b_, "p_a_better_true": float(truth.mean()),
                   "true_delta_mean": float((W["true"][a_] - W["true"][b_]).mean())}
            for p in PROTOCOLS:
                row[f"agree_{p}"] = float(((W[p][a_] > W[p][b_]) == truth).mean())
            pairs.append(row)
        mm = A.groupby("model")[["true"] + PROTOCOLS].mean().reset_index()
        mm.insert(0, "dgp", g)
        maps.append(mm)
    sh = []
    for g, r in reps.groupby("dgp", sort=False):
        st = meta_dgp[g]["s_true"]
        sh.append({"dgp": g, "label": meta_dgp[g]["label"], "s_true": np.nan if st is None else st,
                   "s_hat_mean": float(r["s_hat"].mean()), "s_hat_lo": float(np.percentile(r["s_hat"], 2.5)),
                   "s_hat_hi": float(np.percentile(r["s_hat"], 97.5)),
                   "s_hat_raw_mean": float(r["s_hat_raw"].mean()),
                   "gamma_hat_mean": float(r["gamma_hat"].mean()),
                   "corr_log_effort_log_pop": meta_dgp[g]["corr_log_effort_log_pop"],
                   **({"LR_landcover_mean": float(r["LR_landcover"].mean()),
                       "LRB_landcover_mean": float(r["LRB_landcover"].mean()),
                       "LR_landcover_p_positive": float((r["LR_landcover"] > 0).mean()),
                       "LRB_landcover_p_positive": float((r["LRB_landcover"] > 0).mean())}
                      if "LR_landcover" in r else {})})
    fid = pd.DataFrame(fid).merge(pd.DataFrame(regret), on="dgp").merge(pd.DataFrame(sh), on="dgp")
    return {"fidelity": fid, "pairs": pd.DataFrame(pairs), "maps": pd.concat(maps, ignore_index=True)}
