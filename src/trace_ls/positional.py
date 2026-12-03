"""Training under positional uncertainty: Monte Carlo relocation and location-error EM.

Report-based catalogues give each event a position and an accuracy radius r_i.
The validation protocols of TRACE-LS propagate that uncertainty when maps are
*evaluated* (P2).  This module propagates it when logistic-regression models are
*trained*, and compares three ways of doing so on the same folds, backgrounds and
evaluation replicates as the main validation:

LR        presences at the reported cells (conventional; as in the main validation);
LR-S      presences at the reported cells, criteria replaced by their focal means over
          the median accuracy radius (support matching; as in the main validation);
LR-MC     Monte Carlo multiple relocation: R relocated catalogues are drawn with every
          training event placed area-uniformly in its accuracy disk, one model is
          fitted per catalogue, and the map is the mean of the R linear predictors;
LR-EM     location-error EM: every cell c of the disk D_i is a weighted presence with
          weight w_ic = lambda_c / sum_{c' in D_i} lambda_c', where lambda = exp(eta)
          is the current fitted intensity, so that events are moved towards the cells
          that the model itself makes most likely (the maximum-likelihood estimator of
          a presence-background model whose events are only known to lie in D_i);
          starting from uniform weights, E and M steps alternate until convergence.

LR-B-MC and LR-B-EM add the reporting-bias covariate of LR-B; in the E step the
intensity then includes reporting effort, because an event is more likely to have
occurred where it would also have been reported.  Mapping holds the covariate at
its mean, as for LR-B.

Candidate cells and relocations are restricted to the training region of each fold
(the cells outside the test fold), so that the test fold contributes neither labels
nor covariates to training.  The known-truth experiment fits the same models to
synthetic catalogues with known positions and scores them by their true AUC and by
the recovery of the hazard coefficients.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .geo import GridIndex
from .hashing import sha256_file
from .mcdm import percentile_rank
from .models import LogitModel

MODELS = ["LR", "LR-S", "LR-MC", "LR-EM", "LR-B", "LR-B-MC", "LR-B-EM"]
PAIRS = [("LR-S", "LR"), ("LR-MC", "LR"), ("LR-EM", "LR"), ("LR-EM", "LR-S"), ("LR-MC", "LR-S"),
         ("LR-EM", "LR-MC"), ("LR-B-MC", "LR-B"), ("LR-B-EM", "LR-B"), ("LR-B-EM", "LR-EM")]


# ---------------------------------------------------------------------------- solver
def _newton(Z, y, s, P, beta, tol=1e-10, max_iter=100):
    """Penalised weighted logistic regression on a design ``Z`` with intercept column."""
    def objective(bv):
        eta = Z @ bv
        return float(np.sum(s * (np.logaddexp(0.0, eta) - y * eta)) + 0.5 * np.sum(P * bv * bv))

    f = objective(beta)
    scale = max(1.0, float(s.sum()))
    it = 0
    for it in range(max_iter):
        eta = Z @ beta
        p = 0.5 * (1.0 + np.tanh(0.5 * eta))
        g = Z.T @ (s * (p - y)) + P * beta
        if np.max(np.abs(g)) < tol * scale:
            break
        H = (Z * (s * p * (1 - p))[:, None]).T @ Z + np.diag(P)
        step = np.linalg.solve(H, g)
        t = 1.0
        while True:
            nb = beta - t * step
            fn = objective(nb)
            if fn <= f + 1e-12 * abs(f) or t < 1e-8:
                break
            t *= 0.5
        beta, f = nb, fn
    return beta, it + 1


class WeightedLogit:
    """L2-regularised logistic regression with case weights, solved by Newton's method.

    Minimises  sum_i s_i [log(1 + exp(eta_i)) - y_i eta_i] + ||b||^2 / (2C)  on criteria
    standardised with the case-weighted mean and SD of the training rows (intercept
    not penalised), i.e. the objective of ``LogitModel`` with sample weights.  With one
    presence row per event and class-balanced weights it reproduces ``LogitModel``
    (to the convergence tolerance of its L-BFGS solver).  ``standardise=False`` fits on
    the design as given.
    """

    def __init__(self, C: float = 1.0, standardise: bool = True, tol: float = 1e-10):
        self.C, self.standardise, self.tol = float(C), standardise, tol
        self.mu = self.sd = self.b = None
        self.b0 = 0.0

    def set_scale(self, X, w=None):
        X = np.asarray(X, float)
        if self.standardise:
            self.mu = np.average(X, axis=0, weights=w)
            self.sd = np.sqrt(np.average((X - self.mu) ** 2, axis=0, weights=w))
            self.sd[self.sd == 0] = 1.0
        else:
            self.mu, self.sd = np.zeros(X.shape[1]), np.ones(X.shape[1])
        return self

    def design(self, X):
        return np.column_stack([np.ones(len(X)), (np.asarray(X, float) - self.mu) / self.sd])

    def fit_design(self, Z, y, s, warm=True):
        P = np.full(Z.shape[1], 1.0 / self.C)
        P[0] = 0.0
        beta0 = np.r_[self.b0, self.b] if (warm and self.b is not None) else np.zeros(Z.shape[1])
        beta, self.n_iter = _newton(Z, np.asarray(y, float), np.asarray(s, float), P, beta0, self.tol)
        self.b0, self.b = float(beta[0]), beta[1:].copy()
        return self

    def fit(self, X, y, s, scale_w=None):
        if self.mu is None:
            self.set_scale(X, s if scale_w is None else scale_w)
        return self.fit_design(self.design(X), y, s, warm=False)

    def decision(self, X):
        return self.b0 + ((np.asarray(X, float) - self.mu) / self.sd) @ self.b

    @property
    def std_coef(self):
        return self.b.copy()


# ---------------------------------------------------------------------------- candidates
def disk_candidates(grid: GridIndex, x, y, radius_m, base_rows, allowed=None, tree=None):
    """Cells whose centres lie in each accuracy disk (CSR: indptr, idx).

    The reported cell is always a candidate; with ``allowed`` (boolean per cell),
    candidates are restricted to allowed cells.
    """
    tree = tree or cKDTree(np.column_stack([grid.x, grid.y]))
    parts, ptr = [], [0]
    for xi, yi, ri, bi in zip(np.asarray(x, float), np.asarray(y, float), np.asarray(radius_m, float),
                              np.asarray(base_rows)):
        idx = np.asarray(tree.query_ball_point([xi, yi], ri), dtype=np.int64)
        if allowed is not None and idx.size:
            idx = idx[allowed[idx]]
        idx = np.union1d(idx, [bi])
        parts.append(idx)
        ptr.append(ptr[-1] + idx.size)
    return np.asarray(ptr, np.int64), np.concatenate(parts) if parts else np.empty(0, np.int64)


def _event_of(ptr):
    return np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))


def relocate(ptr, idx, rng, n_real):
    """Uniform draws among each event's candidate cells: array (n_real, n_events)."""
    n = len(ptr) - 1
    size = np.diff(ptr)
    u = rng.random((n_real, n))
    k = np.minimum((u * size).astype(np.int64), size - 1)
    return idx[ptr[:-1][None, :] + k]


# ---------------------------------------------------------------------------- fitting
def _balanced(n_pos, n_bg):
    return (n_pos + n_bg) / (2.0 * n_pos), (n_pos + n_bg) / (2.0 * n_bg)


def fit_em(D, ptr, idx, bg, C=1.0, D_e=None, balanced=True, max_iter=200, tol=1e-6, standardise=True):
    """Location-error EM.  ``D`` is the design for fitting (rows = cells); ``D_e`` the design
    whose intensity defines the E step (defaults to ``D``).  Weighted presences on the same
    cell are pooled, so each M step works on the distinct candidate cells.  Returns
    (model, info)."""
    D_e = D if D_e is None else D_e
    n_ev = len(ptr) - 1
    ev = _event_of(ptr)
    size = np.diff(ptr).astype(float)
    w = 1.0 / size[ev]                                        # uniform start (= expected MC)
    ap, ab = _balanced(n_ev, len(bg)) if balanced else (1.0, 1.0)
    ucell, inv = np.unique(idx, return_inverse=True)
    Xp, Xe = D[ucell], D_e[ucell]
    X = np.vstack([Xp, D[bg]])
    y = np.r_[np.ones(ucell.size), np.zeros(len(bg))]
    model = WeightedLogit(C, standardise=standardise)
    w_cell = np.bincount(inv, weights=w, minlength=ucell.size)
    model.set_scale(X, np.r_[w_cell, np.ones(len(bg))])
    Z = model.design(X)
    hist = []
    it = 0
    for it in range(max_iter):
        w_cell = np.bincount(inv, weights=w, minlength=ucell.size)
        model.fit_design(Z, y, np.r_[w_cell * ap, np.full(len(bg), ab)], warm=True)
        eta = model.decision(Xe)[inv]
        e = np.exp(eta - np.maximum.reduceat(eta, ptr[:-1])[ev])
        w_new = e / np.add.reduceat(e, ptr[:-1])[ev]
        delta = float(np.max(np.abs(w_new - w)))
        hist.append(delta)
        w = w_new
        if delta < tol:
            break
    w_cell = np.bincount(inv, weights=w, minlength=ucell.size)
    model.fit_design(Z, y, np.r_[w_cell * ap, np.full(len(bg), ab)], warm=True)
    eff = 1.0 / np.add.reduceat(w * w, ptr[:-1])               # effective number of cells per event
    return model, {"iterations": it + 1, "converged": bool(hist and hist[-1] < tol),
                   "max_weight_change_last": hist[-1] if hist else 0.0,
                   "median_effective_cells": float(np.median(eff)),
                   "median_candidate_cells": float(np.median(size)),
                   "distinct_candidate_cells": int(ucell.size)}


def fit_mc(D, reloc, bg, C=1.0):
    """Monte Carlo multiple relocation: one ``LogitModel`` per relocated catalogue."""
    return [LogitModel(C=C).fit(np.vstack([D[r], D[bg]]), np.r_[np.ones(len(r)), np.zeros(len(bg))])
            for r in reloc]


def mc_decision(models, D):
    return np.mean([m.decision(D) for m in models], axis=0)


def mc_coef(models):
    return np.mean([m.std_coef for m in models], axis=0)


# ---------------------------------------------------------------------------- real data
def cross_fit_positional(ctx, events: pd.DataFrame, cell_fold, bg_rows, C, rng, n_mc=50,
                         em_max_iter=200, em_tol=1e-6, return_fold_scores=False):
    """Cross-fitted within-fold percentiles of the seven models, and their coefficients."""
    n = ctx.X.shape[0]
    rows = events["row"].to_numpy()
    ex, ey = events["x_m"].to_numpy(float), events["y_m"].to_numpy(float)
    rad = events["accuracy_km"].to_numpy(float) * 1000.0
    tree = cKDTree(np.column_stack([ctx.grid.x, ctx.grid.y]))
    k = int(cell_fold.max()) + 1
    pct = {m: np.full(n, np.nan) for m in MODELS}
    ev_fold = cell_fold[rows]
    folds, coef = [], {}
    names = list(ctx.ids)
    bnames = names + [ctx.bias_name]

    def fit_all(tr_ev, tr_bg, allowed):
        pos = rows[tr_ev]
        ptr, idx = disk_candidates(ctx.grid, ex[tr_ev], ey[tr_ev], rad[tr_ev], pos, allowed, tree)
        reloc = relocate(ptr, idx, rng, n_mc)
        lr = LogitModel(C=C).fit(np.vstack([ctx.X[pos], ctx.X[tr_bg]]), np.r_[np.ones(pos.size), np.zeros(tr_bg.size)])
        lrs = LogitModel(C=C).fit(np.vstack([ctx.Xs[pos], ctx.Xs[tr_bg]]), np.r_[np.ones(pos.size), np.zeros(tr_bg.size)])
        lrb = LogitModel(C=C).fit(np.vstack([ctx.XB[pos], ctx.XB[tr_bg]]), np.r_[np.ones(pos.size), np.zeros(tr_bg.size)])
        mc = fit_mc(ctx.X, reloc, tr_bg, C)
        bmc = fit_mc(ctx.XB, reloc, tr_bg, C)
        em, em_info = fit_em(ctx.X, ptr, idx, tr_bg, C, max_iter=em_max_iter, tol=em_tol)
        bem, bem_info = fit_em(ctx.XB, ptr, idx, tr_bg, C, max_iter=em_max_iter, tol=em_tol)
        scores = {"LR": lr.decision(ctx.X), "LR-S": lrs.decision(ctx.Xs), "LR-MC": mc_decision(mc, ctx.X),
                  "LR-EM": em.decision(ctx.X), "LR-B": lrb.decision(ctx.XB_pred),
                  "LR-B-MC": mc_decision(bmc, ctx.XB_pred), "LR-B-EM": bem.decision(ctx.XB_pred)}
        cf = {"LR": dict(zip(names, map(float, lr.std_coef))),
              "LR-S": dict(zip(names, map(float, lrs.std_coef))),
              "LR-MC": dict(zip(names, map(float, mc_coef(mc)))),
              "LR-EM": dict(zip(names, map(float, em.std_coef))),
              "LR-B": dict(zip(bnames, map(float, lrb.std_coef))),
              "LR-B-MC": dict(zip(bnames, map(float, mc_coef(bmc)))),
              "LR-B-EM": dict(zip(bnames, map(float, bem.std_coef)))}
        return scores, cf, {"LR-EM": em_info, "LR-B-EM": bem_info,
                            "n_candidate_cells": int(idx.size)}

    fold_scores = {}
    for f in range(k):
        tr_ev = np.flatnonzero(ev_fold != f)
        tr_bg = bg_rows[cell_fold[bg_rows] != f]
        scores, cf, info = fit_all(tr_ev, tr_bg, cell_fold != f)
        cells = np.flatnonzero(cell_fold == f)
        for nm, sc in scores.items():
            pct[nm][cells] = percentile_rank(sc[cells])
            fold_scores.setdefault(nm, [None] * k)[f] = np.asarray(sc, float)
        folds.append({"fold": f, "std_coef": cf, **info})
    scores, cf, info = fit_all(np.arange(len(rows)), bg_rows, None)
    full = {"std_coef": cf, **info}
    if return_fold_scores:
        return pct, {"folds": folds, "full_fit": full}, scores, fold_scores
    return pct, {"folds": folds, "full_fit": full}, scores


# ---------------------------------------------------------------------------- known truth
def run_simulation(run_dir, out_dir, beta, gamma, criteria, n_rep=100, n_mc=20, bg_ratio=10,
                   seed=20261119, cell_size=500.0, support_radius_km=5.0, em_max_iter=200, em_tol=1e-6):
    """Known-truth test of the training strategies.

    Synthetic catalogues are drawn as in the main known-truth experiment (hazard
    exp(Z beta), reporting effort (pop + 1)^gamma, radii resampled from the catalogue,
    reported positions area-uniform in the disks).  Each model is fitted to the
    reported catalogue and scored by its true AUC; LR* and LR-B* are the same models
    fitted to the (normally unknown) true positions, the attainable reference.
    """
    from .simulation import _report
    run, out = Path(run_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cm = pd.read_csv(run / "criteria_matrix.csv")
    ev = pd.read_csv(run / "events.csv")
    crit = list(criteria)
    X = cm[crit].to_numpy(float)
    mu, sd = X.mean(0), X.std(0)
    Z = (X - mu) / sd
    n = len(cm)
    n_events = len(ev)
    grid = GridIndex(cm.x_m.to_numpy(), cm.y_m.to_numpy(), cell_size)
    tree = cKDTree(np.column_stack([grid.x, grid.y]))
    Xs = np.column_stack([grid.focal_mean(X[:, j], support_radius_km * 1000.0) for j in range(X.shape[1])])
    Zs = (Xs - Xs.mean(0)) / Xs.std(0)
    radii_km = ev["accuracy_km"].to_numpy(float)
    pop = np.clip(cm["pop"].fillna(0).to_numpy(float), 0, None)
    lp = np.log1p(pop)
    ZB = np.column_stack([Z, lp])
    ZBc = np.column_stack([Z, np.full(n, lp.mean())])
    beta = np.asarray(beta, float)
    eta = Z @ beta
    lam = np.exp(eta - eta.max())
    detect = (pop + 1.0) ** gamma
    rng = np.random.default_rng(seed)

    def true_auc(score):
        u = percentile_rank(score)
        return float(np.sum(lam * u) / lam.sum())

    def plain(D, pos, bg):                 # the main experiment's LR: C = 1, no class weights
        Xt = np.vstack([D[pos], D[bg]])
        yt = np.r_[np.ones(len(pos)), np.zeros(len(bg))]
        return WeightedLogit(1.0, standardise=False).fit(Xt, yt, np.ones(len(yt)))

    scen = [("catalogue radii, no reporting bias", False), ("catalogue radii, reporting bias", True)]
    rows_auc, rows_coef, rows_em = [], [], []
    for s_name, bias in scen:
        w_true = lam * (detect if bias else 1.0)
        p_true = w_true / w_true.sum()
        for rep in range(n_rep):
            true_rows = rng.choice(n, size=n_events, replace=False, p=p_true)
            r_km = rng.choice(radii_km, size=n_events, replace=True)
            rep_rows, xr, yr = _report(grid, x=grid.x[true_rows], y=grid.y[true_rows],
                                       radius_m=r_km * 1000.0, rng=rng)
            bg = rng.choice(n, size=bg_ratio * n_events, replace=False)
            ptr, idx = disk_candidates(grid, xr, yr, r_km * 1000.0, rep_rows, None, tree)
            reloc = relocate(ptr, idx, rng, n_mc)
            fits = {"LR*": (plain(Z, true_rows, bg), Z), "LR": (plain(Z, rep_rows, bg), Z),
                    "LR-S": (plain(Zs, rep_rows, bg), Zs),
                    "LR-B*": (plain(ZB, true_rows, bg), ZBc), "LR-B": (plain(ZB, rep_rows, bg), ZBc)}
            scores = {k: m.decision(D) for k, (m, D) in fits.items()}
            coefs = {k: m.b[:len(crit)] for k, (m, _) in fits.items() if k != "LR-S"}
            for nm, D, Dmap in (("LR-MC", Z, Z), ("LR-B-MC", ZB, ZBc)):
                ms = [plain(D, r, bg) for r in reloc]
                scores[nm] = np.mean([m.decision(Dmap) for m in ms], axis=0)
                coefs[nm] = np.mean([m.b[:len(crit)] for m in ms], axis=0)
            for nm, D, Dmap in (("LR-EM", Z, Z), ("LR-B-EM", ZB, ZBc)):
                m, info = fit_em(D, ptr, idx, bg, 1.0, balanced=False, standardise=False,
                                 max_iter=em_max_iter, tol=em_tol)
                scores[nm] = m.decision(Dmap)
                coefs[nm] = m.b[:len(crit)]
                rows_em.append({"scenario": s_name, "rep": rep, "model": nm, **info})
            for nm, sc in scores.items():
                rows_auc.append({"scenario": s_name, "rep": rep, "model": nm, "true_auc": true_auc(sc)})
            for nm, b in coefs.items():
                rows_coef.append({"scenario": s_name, "rep": rep, "model": nm,
                                  **{c: float(v) for c, v in zip(crit, b)}})
    auc = pd.DataFrame(rows_auc)
    coef = pd.DataFrame(rows_coef)
    emi = pd.DataFrame(rows_em)
    # paired differences in true AUC against the reference of each family (same catalogue and
    # background): LR for the uniform-background models, LR-B for the bias-controlled ones; the
    # positional gap is the gain of the same reference fitted to the true positions (LR*, LR-B*)
    piv = auc.pivot_table(index=["scenario", "rep"], columns="model", values="true_auc")
    summ = []
    for s_name, _ in scen:
        P = piv.loc[s_name]
        for nm in P.columns:
            ref, gold = ("LR-B", "LR-B*") if nm.startswith("LR-B") else ("LR", "LR*")
            v = P[nm].to_numpy()
            d = v - P[ref].to_numpy()
            gap = float(np.mean(P[gold].to_numpy() - P[ref].to_numpy()))
            summ.append({"scenario": s_name, "model": nm, "reference": ref,
                         "true_auc_mean": float(v.mean()),
                         "true_auc_lo": float(np.percentile(v, 2.5)), "true_auc_hi": float(np.percentile(v, 97.5)),
                         "delta_vs_ref_mean": float(d.mean()), "delta_vs_ref_lo": float(np.percentile(d, 2.5)),
                         "delta_vs_ref_hi": float(np.percentile(d, 97.5)), "p_better_than_ref": float((d > 0).mean()),
                         "positional_gap_of_ref": gap,
                         "share_of_positional_gap_recovered": float(np.mean(d) / gap) if gap > 0 else np.nan})
    summ = pd.DataFrame(summ)
    stats = []
    for (s_name, nm), g in coef.groupby(["scenario", "model"]):
        for c, bt in zip(crit, beta):
            v = g[c].to_numpy()
            stats.append({"scenario": s_name, "model": nm, "criterion": c, "true": float(bt),
                          "mean": float(v.mean()), "lo": float(np.percentile(v, 2.5)),
                          "hi": float(np.percentile(v, 97.5)), "bias": float(v.mean() - bt),
                          "p_wrong_sign": float(np.mean(np.sign(v) != np.sign(bt))) if bt != 0 else np.nan})
    cs = pd.DataFrame(stats)
    kw = dict(index=False, lineterminator="\n")
    auc.to_csv(out / "pos_sim_true_auc_replicates.csv", float_format="%.6g", **kw)
    coef.to_csv(out / "pos_sim_coefficients.csv", float_format="%.6g", **kw)
    emi.to_csv(out / "pos_sim_em_convergence.csv", float_format="%.6g", **kw)
    summ.to_csv(out / "pos_sim_summary.csv", float_format="%.4f", **kw)
    cs.to_csv(out / "pos_sim_coefficients_summary.csv", float_format="%.4f", **kw)
    meta = {"inputs": {f: sha256_file(run / f) for f in ("criteria_matrix.csv", "events.csv")},
            "beta_per_sd": dict(zip(crit, map(float, beta))), "gamma": float(gamma), "n_rep": n_rep,
            "n_mc": n_mc, "bg_ratio": bg_ratio, "seed": seed, "support_radius_km": support_radius_km,
            "em_max_iter": em_max_iter, "em_tol": em_tol, "n_events": n_events}
    (out / "pos_sim_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    return {"summary": summ, "coef": cs, "em": emi, "meta": meta}
