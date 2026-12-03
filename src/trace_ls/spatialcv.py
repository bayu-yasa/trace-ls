"""Sensitivity of the validation to the cross-validation design.

The main validation uses 25 km x 25 km blocks in five folds.  This module repeats
the complete validation (cross-fitting, fold-consistent relocation, conventional and
target-group AUC with two-stage intervals) for other designs - smaller and larger
blocks, a buffered design that drops training events and background cells within a
given distance of the test fold, and non-spatial random folds - and reports how the
ranking of configurations and the key paired differences change.  It also estimates
the spatial autocorrelation range of every criterion (exponential variogram), the
quantity commonly used to choose block sizes (Roberts et al., 2017; Valavi et al., 2019).
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from .validation import assign_folds, cross_fit, evaluate


def variogram_ranges(X, ids, x, y, rng, n_sample=2500, max_dist_m=150000.0, n_bins=30):
    """Empirical semivariograms of the standardised criteria and fitted exponential ranges."""
    idx = rng.choice(X.shape[0], size=min(n_sample, X.shape[0]), replace=False)
    xy = np.column_stack([x[idx], y[idx]])
    d = pdist(xy)
    keep = d <= max_dist_m
    d = d[keep]
    edges = np.linspace(0, max_dist_m, n_bins + 1)
    b = np.digitize(d, edges) - 1
    mid = 0.5 * (edges[1:] + edges[:-1])
    rows, curves = [], []

    def expo(h, c0, c, a):
        return c0 + c * (1.0 - np.exp(-3.0 * h / a))
    for j, cid in enumerate(ids):
        v = X[idx, j]
        v = (v - v.mean()) / v.std()
        g = 0.5 * pdist(v[:, None], "sqeuclidean")[keep]
        sv = np.bincount(b, weights=g, minlength=n_bins)[:n_bins] / np.maximum(np.bincount(b, minlength=n_bins)[:n_bins], 1)
        ok = np.isfinite(sv) & (sv > 0)
        try:
            p, _ = curve_fit(expo, mid[ok], sv[ok], p0=[0.1, 1.0, 30000.0],
                             bounds=([0, 0, 500.0], [5, 10, 2e6]), maxfev=20000)
            c0, c, a = map(float, p)
        except RuntimeError:
            c0, c, a = np.nan, np.nan, np.nan
        rows.append({"criterion": cid, "practical_range_km": a / 1000.0, "nugget": c0, "partial_sill": c,
                     "sill_reached_within_max": bool(a <= max_dist_m)})
        curves.append(pd.DataFrame({"criterion": cid, "distance_km": mid / 1000.0, "semivariance": sv}))
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def run_schemes(ctx, specs, w_exp, events, bg_rows, bg_tg_rows, C, ensembles, cfg, pop, schemes, seed,
                pairs, n_boot=500, main_fold=None):
    """Repeat the validation for each design in ``schemes``.

    ``schemes``: list of dicts {"name", "type": "main"|"block"|"random", "block_km", "buffer_km",
    "repeats"}.  "main" re-uses the fold assignment of the main validation; other designs are
    repeated with independent fold assignments, and AUCs and paired differences are averaged
    over the repeats (their range shows the effect of the fold assignment itself).
    """
    ev_rows = events["row"].to_numpy()
    k = int(cfg["validation"]["n_folds"])
    summ, prs, info = [], [], []
    for i, sc in enumerate(schemes):
        reps = 1 if sc.get("type") == "main" else int(sc.get("repeats", 1))
        for rep in range(reps):
            rng_f = np.random.default_rng(np.random.SeedSequence([seed, 31, i, rep]))
            rng_e = np.random.default_rng(np.random.SeedSequence([seed, 32, i, rep]))
            typ = sc.get("type", "block")
            if typ == "main":
                # replay the relocation stream of the main validation: identical P1/P2 values
                rng_e = np.random.default_rng(np.random.SeedSequence(seed).spawn(6)[2])
            if typ == "main":
                cell_fold = np.asarray(main_fold)
                boot_block = float(cfg["validation"]["block_size_km"])
            elif typ == "random":
                cell_fold = rng_f.integers(0, k, ctx.X.shape[0])
                boot_block = float(cfg["validation"]["block_size_km"])
            else:
                cell_fold, _ = assign_folds(ctx.x, ctx.y, ev_rows, float(sc["block_km"]) * 1000.0, k, rng_f)
                boot_block = float(sc["block_km"])
            pct, finfo, fs = cross_fit(ctx, specs, w_exp, ev_rows, cell_fold, bg_rows, C, bg_tg_rows=bg_tg_rows,
                                       ensembles=ensembles, buffer_m=float(sc.get("buffer_km", 0.0)) * 1000.0)
            ecfg = copy.deepcopy(cfg)
            ecfg["validation"]["block_size_km"] = boot_block
            ecfg["validation"]["bootstrap_replicates"] = int(n_boot)
            ecfg["validation"]["pairs"] = [list(p) for p in pairs]
            ecfg["validation"]["p2_priors"] = ["uniform"]
            val = evaluate(ctx, pct, events, cell_fold, ecfg, rng_e, pop=pop, fold_scores=fs)
            sm = val["summary"]
            sm.insert(0, "repeat", rep)
            sm.insert(0, "scheme", sc["name"])
            summ.append(sm[["scheme", "repeat", "model", "auc_P1", "auc_P2_mean", "auc_TG_P2_mean",
                            "auc_TG_2s_lo", "auc_TG_2s_hi", "auc_2s_lo", "auc_2s_hi"]])
            pp = val["pairs"]
            pp = pp[pp["scope"].isin(["all events, P2 uniform", "all events, P2 uniform, target-group AUC"])].copy()
            pp.insert(0, "repeat", rep)
            pp.insert(0, "scheme", sc["name"])
            prs.append(pp)
            info.append({"scheme": sc["name"], "repeat": rep,
                         "events_per_fold": np.bincount(cell_fold[ev_rows], minlength=k).tolist(),
                         "n_train_events_mean": float(np.mean([f["n_events_train"] for f in finfo])),
                         "share_relocations_outside_fold": val["share_relocations_outside_fold"]})
    S_all = pd.concat(summ, ignore_index=True)
    P_all = pd.concat(prs, ignore_index=True)
    order = [sc["name"] for sc in schemes]
    S = (S_all.groupby(["scheme", "model"], sort=False)
         .agg(auc_P1=("auc_P1", "mean"), auc_P2_mean=("auc_P2_mean", "mean"), auc_P2_min=("auc_P2_mean", "min"),
              auc_P2_max=("auc_P2_mean", "max"), auc_TG_P2_mean=("auc_TG_P2_mean", "mean"),
              auc_TG_P2_min=("auc_TG_P2_mean", "min"), auc_TG_P2_max=("auc_TG_P2_mean", "max"),
              n_repeats=("repeat", "nunique")).reset_index())
    S["rank_conv"] = S.groupby("scheme")["auc_P2_mean"].rank(ascending=False, method="min").astype(int)
    S["rank_TG"] = S.groupby("scheme")["auc_TG_P2_mean"].rank(ascending=False, method="min").astype(int)
    P = (P_all.groupby(["scheme", "scope", "model_a", "model_b"], sort=False)
         .agg(delta_mean=("delta_mean", "mean"), delta_min=("delta_mean", "min"), delta_max=("delta_mean", "max"),
              lo_mean=("delta_lo", "mean"), hi_mean=("delta_hi", "mean"),
              share_repeats_positive=("delta_mean", lambda v: float((v > 0).mean()))).reset_index())
    base = order[0]
    B = S[S.scheme == base].set_index("model")
    agree = []
    for name in order:
        g = S[S.scheme == name].set_index("model").loc[B.index]
        agree.append({"scheme": name, "n_repeats": int(g["n_repeats"].iloc[0]),
                      "spearman_TG_vs_base": float(spearmanr(g["auc_TG_P2_mean"], B["auc_TG_P2_mean"]).statistic),
                      "spearman_conv_vs_base": float(spearmanr(g["auc_P2_mean"], B["auc_P2_mean"]).statistic),
                      "spearman_TG_vs_conv": float(spearmanr(g["auc_TG_P2_mean"], g["auc_P2_mean"]).statistic),
                      "best_TG": str(g["auc_TG_P2_mean"].idxmax()), "best_conv": str(g["auc_P2_mean"].idxmax())})
    I = pd.DataFrame(info)
    return S, P, pd.DataFrame(agree), S_all, I
