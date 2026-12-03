"""Spatial cross-validation with positional-uncertainty propagation.

Protocols
---------
P1  point     : each event is evaluated at the grid cell containing its
                reported coordinate (conventional practice).
P2  positional: each event is relocated area-uniformly inside its reported
                accuracy disk (rho = r sqrt(U)), R times; metrics are summarised
                over realisations.  The mean of P2 equals the disk-averaged
                (support-integrated) evaluation.

Metrics are computed on *cross-fitted within-fold percentiles*: every cell is
scored by the model whose test fold contains that cell (spatial blocks), and
its percentile is computed among the cells of that fold.  For a set of events
the mean percentile equals the area-based ROC AUC (prediction-rate AUC) and
``capture@k`` is the share of events falling in the top-k fraction of area.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .geo import sample_cells_weighted, GridIndex, sample_in_disks
from .mcdm import (Promethee, Topsis, check_weights, minmax_normalise, percentile_rank,
                   weighted_percentile_rank)
from .models import LogitModel
from .weights import critic_weights, entropy_weights, lr_weights


@dataclass
class ModelSpec:
    name: str
    family: str      # SAW | TOPSIS | PROM | LR | LRS | B0
    weights: str     # exp | ent | crit | lr | -


def default_specs(include_b0: bool = True) -> list[ModelSpec]:
    specs = [ModelSpec("B0-proposal", "B0", "-")] if include_b0 else []
    for wname in ("exp", "ent", "crit", "lr"):
        for fam in ("SAW", "TOPSIS", "PROM"):
            specs.append(ModelSpec(f"{fam}-{wname}", fam, wname))
    specs += [ModelSpec("LR", "LR", "-"), ModelSpec("LR-S", "LRS", "-")]
    return specs


def extra_specs(extra) -> list[ModelSpec]:
    """Optional models addressing catalogue biases.

    LR-TG    logistic regression with a target-group (population-weighted) background;
    LR-L     logistic regression with one-hot lithological groups instead of ordinal scores;
    LR-B     logistic regression with a reporting-bias covariate (log population) that is
             held constant for mapping (model-based bias control);
    SAW-lrb / PROM-lrb  MCDM with weights from the LR-B criterion coefficients.
    """
    table = {"LR-TG": ModelSpec("LR-TG", "LRT", "-"), "LR-L": ModelSpec("LR-L", "LRL", "-"),
             "LR-B": ModelSpec("LR-B", "LRB", "-"), "SAW-lrb": ModelSpec("SAW-lrb", "SAW", "lrb"),
             "TOPSIS-lrb": ModelSpec("TOPSIS-lrb", "TOPSIS", "lrb"),
             "PROM-lrb": ModelSpec("PROM-lrb", "PROM", "lrb")}
    return [table[e] for e in extra if e in table]


@dataclass
class Context:
    X: np.ndarray
    directions: list
    ids: list
    x: np.ndarray
    y: np.ndarray
    grid: GridIndex
    R: np.ndarray = None
    topsis: Topsis = None
    prom: Promethee = None
    b0: np.ndarray = None
    Xs: np.ndarray = None
    XL: np.ndarray = None          # design for LR-L: criteria without material + lithology groups
    XL_names: list = None
    XB: np.ndarray = None          # design for LR-B: criteria + reporting-bias covariate
    XB_pred: np.ndarray = None     # same, bias covariate fixed at its mean (for mapping)
    bias_name: str = None
    w: dict = field(default_factory=dict)

    def set_bias_covariate(self, values, name: str = "log1p_pop"):
        """Reporting-bias covariate for LR-B (model-based control of observer bias).

        The model is fitted with the covariate and mapped with the covariate held at
        its mean, so that the map ranks cells by the criteria alone, net of where
        events are more likely to be reported.
        """
        b = np.asarray(values, float)
        self.XB = np.column_stack([self.X, b])
        self.XB_pred = np.column_stack([self.X, np.full(b.size, b.mean())])
        self.bias_name = name

    def set_lithology_groups(self, groups, material_id: str = "material", reference: str = "alluvial"):
        """One-hot lithological groups (reference category dropped) for the LR-L model."""
        g = pd.Series(groups).fillna("").astype(str)
        cats = sorted(c for c in g.unique() if c and c != reference)
        keep = [j for j, i in enumerate(self.ids) if i != material_id]
        D = np.column_stack([(g == c).to_numpy(float) for c in cats]) if cats else np.empty((len(g), 0))
        self.XL = np.column_stack([self.X[:, keep], D])
        self.XL_names = [self.ids[j] for j in keep] + [f"litho:{c}" for c in cats]

    @classmethod
    def build(cls, X, directions, ids, x, y, cell_size, cfg, b0=None):
        grid = GridIndex(x, y, cell_size)
        ctx = cls(np.asarray(X, float), list(directions), list(ids), np.asarray(x, float),
                  np.asarray(y, float), grid)
        ctx.R = minmax_normalise(ctx.X, ctx.directions)
        if cfg.get("topsis_normalisation", "minmax") == "minmax":
            # same robust min-max inputs as SAW (already oriented: 1 = most susceptible)
            ctx.topsis = Topsis(ctx.R, ["benefit"] * ctx.R.shape[1], normalise="none")
        else:
            ctx.topsis = Topsis(ctx.X, ctx.directions, normalise="vector")
        pc = cfg.get("promethee", {})
        from .mcdm import promethee_thresholds
        q, p = promethee_thresholds(ctx.X, pc.get("q_frac", 0.05), pc.get("p_frac", 0.5))
        ctx.prom = Promethee(ctx.X, ctx.directions, q, p)
        ctx.prom_q, ctx.prom_p = q, p
        ctx.b0 = b0
        ctx.w["ent"] = entropy_weights(ctx.R)
        ctx.w["crit"] = critic_weights(ctx.R)
        rad = float(cfg["validation"].get("support_radius_km", 5.0)) * 1000.0
        ctx.Xs = np.column_stack([grid.focal_mean(ctx.X[:, j], rad) for j in range(ctx.X.shape[1])])
        return ctx

    def mcdm_score(self, family: str, w) -> np.ndarray:
        w = check_weights(w)
        if family == "SAW":
            return self.R @ w
        if family == "TOPSIS":
            return self.topsis.closeness(w)
        if family == "PROM":
            return self.prom.net_flow(w)
        raise ValueError(family)


def assign_folds(x, y, event_rows, block_m: float, k: int, rng: np.random.Generator):
    """Assign square spatial blocks to k folds, balancing event counts."""
    bx = np.floor(np.asarray(x) / block_m).astype(np.int64)
    by = np.floor(np.asarray(y) / block_m).astype(np.int64)
    _, block = np.unique(np.column_stack([bx, by]), axis=0, return_inverse=True)
    block = block.ravel()
    nb = block.max() + 1
    ev_counts = np.bincount(block[event_rows], minlength=nb)
    cell_counts = np.bincount(block, minlength=nb)
    order = rng.permutation(nb)
    order = order[np.argsort(-ev_counts[order], kind="stable")]
    fold_of_block = np.empty(nb, dtype=np.int64)
    ev_load = np.zeros(k)
    cell_load = np.zeros(k)
    for b in order:
        if ev_counts[b] > 0:
            cand = np.flatnonzero(ev_load == ev_load.min())
        else:
            cand = np.flatnonzero(cell_load == cell_load.min())
        f = cand[np.argmin(cell_load[cand])]
        fold_of_block[b] = f
        ev_load[f] += ev_counts[b]
        cell_load[f] += cell_counts[b]
    return fold_of_block[block], block


def _fit_lr(X, rows_pos, rows_bg, C):
    Xt = np.vstack([X[rows_pos], X[rows_bg]])
    yt = np.concatenate([np.ones(len(rows_pos)), np.zeros(len(rows_bg))])
    return LogitModel(C=C).fit(Xt, yt)


def score_all(ctx: Context, specs, w_exp, lr_model, lrs_model, w_lr, extra_models=None) -> dict:
    out = {}
    extra_models = extra_models or {}
    for s in specs:
        if s.family == "B0":
            out[s.name] = ctx.b0
        elif s.family == "LR":
            out[s.name] = lr_model.decision(ctx.X)
        elif s.family == "LRS":
            out[s.name] = lrs_model.decision(ctx.Xs)
        elif s.family == "LRT":
            out[s.name] = extra_models["LRT"].decision(ctx.X)
        elif s.family == "LRL":
            out[s.name] = extra_models["LRL"].decision(ctx.XL)
        elif s.family == "LRB":
            out[s.name] = extra_models["LRB"].decision(ctx.XB_pred)
        else:
            w = {"exp": w_exp, "ent": ctx.w["ent"], "crit": ctx.w["crit"], "lr": w_lr,
                 "lrb": extra_models.get("w_lrb")}[s.weights]
            out[s.name] = ctx.mcdm_score(s.family, w)
    return out


def _fit_extra(ctx: Context, specs, pos, bg, bg_tg, C) -> dict:
    fams = {s.family for s in specs}
    m = {}
    if "LRT" in fams:
        m["LRT"] = _fit_lr(ctx.X, pos, bg_tg, C)
    if "LRL" in fams:
        m["LRL"] = _fit_lr(ctx.XL, pos, bg, C)
    if "LRB" in fams or any(s.weights == "lrb" for s in specs):
        m["LRB"] = _fit_lr(ctx.XB, pos, bg, C)
        m["w_lrb"] = lr_weights(m["LRB"].std_coef[:ctx.X.shape[1]], ctx.directions)
    return m


class FoldRanker:
    """Fold-consistent percentiles of one model.

    ``fold_scores[f]`` is the score of every cell under the model fitted without
    fold ``f``.  A value is ranked against the cells of fold ``f`` only, so an event
    of fold ``f`` that is relocated across the fold boundary is still scored by the
    model that did not see it and compared with the background of its own test fold
    (no leakage through relocation).  Percentiles are mid-rank:
    (W(S < s) + W(S = s) / 2) / W, with unit or reporting-effort weights.
    """

    def __init__(self, fold_scores, cell_fold):
        self.fold_scores = fold_scores
        self.k = len(fold_scores)
        self.cells = [np.flatnonzero(cell_fold == f) for f in range(self.k)]
        self.order, self.sorted = [], []
        for f in range(self.k):
            s = np.asarray(fold_scores[f], float)[self.cells[f]]
            o = np.argsort(s, kind="stable")
            self.order.append(o)
            self.sorted.append(s[o])

    def index(self, ev_fold, rows_mat):
        rows_mat = np.asarray(rows_mat)
        lo = np.zeros(rows_mat.shape, np.int64)
        hi = np.zeros(rows_mat.shape, np.int64)
        for f in range(self.k):
            cols = np.flatnonzero(ev_fold == f)
            if cols.size == 0:
                continue
            v = np.asarray(self.fold_scores[f], float)[rows_mat[..., cols]]
            lo[..., cols] = np.searchsorted(self.sorted[f], v, "left")
            hi[..., cols] = np.searchsorted(self.sorted[f], v, "right")
        return lo, hi

    def pct(self, ev_fold, lo, hi, weights=None):
        out = np.full(lo.shape, np.nan)
        for f in range(self.k):
            cols = np.flatnonzero(ev_fold == f)
            if cols.size == 0:
                continue
            L, H = lo[..., cols], hi[..., cols]
            if weights is None:
                out[..., cols] = (L + 0.5 * (H - L)) / self.cells[f].size
            else:
                w = np.asarray(weights, float)[self.cells[f]][self.order[f]]
                cw = np.concatenate([[0.0], np.cumsum(w)])
                out[..., cols] = (cw[L] + 0.5 * (cw[H] - cw[L])) / cw[-1]
        return out

    def all_cells(self, f):
        """Percentile of every cell under model ``f`` relative to the cells of fold ``f``."""
        v = np.asarray(self.fold_scores[f], float)
        lo = np.searchsorted(self.sorted[f], v, "left")
        hi = np.searchsorted(self.sorted[f], v, "right")
        return (lo + 0.5 * (hi - lo)) / self.cells[f].size


def _buffer_mask(ctx: Context, rows, test_cells, buffer_m: float):
    """True for training rows farther than ``buffer_m`` from every cell of the test fold."""
    if buffer_m <= 0 or rows.size == 0:
        return np.ones(rows.size, bool)
    from scipy.spatial import cKDTree
    tree = cKDTree(np.column_stack([ctx.x[test_cells], ctx.y[test_cells]]))
    d, _ = tree.query(np.column_stack([ctx.x[rows], ctx.y[rows]]), k=1)
    return d > buffer_m


def cross_fit(ctx: Context, specs, w_exp, event_rows, cell_fold, bg_rows, C=1.0, bg_tg_rows=None,
              ensembles=None, buffer_m: float = 0.0):
    """Cross-fitted within-fold percentiles for every model.

    Returns the within-fold percentiles of the cells of each fold, per-fold
    information and, for fold-consistent evaluation of relocated events, the score of
    every cell under every fold model.  ``ensembles`` maps a name to member models;
    an ensemble scores a cell by the mean of its members' percentiles relative to the
    fold, so it is cross-validated like any other configuration.  With ``buffer_m``
    training events and background cells closer than that distance to the test fold
    are excluded (buffered spatial cross-validation).
    """
    n = ctx.X.shape[0]
    k = int(cell_fold.max()) + 1
    pct = {s.name: np.full(n, np.nan) for s in specs}
    fold_scores = {s.name: [None] * k for s in specs}
    ev_fold = cell_fold[event_rows]
    bg_fold = cell_fold[bg_rows]
    fold_info = []
    for f in range(k):
        cells = np.flatnonzero(cell_fold == f)
        tr_pos = event_rows[ev_fold != f]
        tr_bg = bg_rows[bg_fold != f]
        tr_tg = None if bg_tg_rows is None else bg_tg_rows[cell_fold[bg_tg_rows] != f]
        if buffer_m > 0:
            tr_pos = tr_pos[_buffer_mask(ctx, tr_pos, cells, buffer_m)]
            tr_bg = tr_bg[_buffer_mask(ctx, tr_bg, cells, buffer_m)]
            if tr_tg is not None:
                tr_tg = tr_tg[_buffer_mask(ctx, tr_tg, cells, buffer_m)]
        lr = _fit_lr(ctx.X, tr_pos, tr_bg, C)
        lrs = _fit_lr(ctx.Xs, tr_pos, tr_bg, C)
        w_lr = lr_weights(lr.std_coef, ctx.directions)
        extra = _fit_extra(ctx, specs, tr_pos, tr_bg, tr_tg, C)
        scores = score_all(ctx, specs, w_exp, lr, lrs, w_lr, extra)
        for name, sc in scores.items():
            fold_scores[name][f] = np.asarray(sc, float)
            pct[name][cells] = percentile_rank(sc[cells])
        info = {"fold": f, "n_cells": int(cells.size),
                "n_events_test": int((ev_fold == f).sum()),
                "n_events_train": int(tr_pos.size),
                "lr_std_coef": dict(zip(ctx.ids, map(float, lr.std_coef))),
                "w_lr": dict(zip(ctx.ids, map(float, w_lr))),
                "sign_conflicts": [i for i, b, d in zip(ctx.ids, lr.std_coef, ctx.directions)
                                   if (b < 0) == (d == "benefit")]}
        if "LRB" in extra:
            m = extra["LRB"]
            info["lrb_std_coef"] = dict(zip(ctx.ids + [ctx.bias_name], map(float, m.std_coef)))
            # coefficient of the unstandardised bias covariate (used to put a share of the
            # population effect back into the map, Section "reporting share")
            info["lrb_bias_coef_unstd"] = float(m.std_coef[-1] / m.scaler.scale_[-1])
        fold_info.append(info)
    for ens, members in (ensembles or {}).items():
        members = [m for m in members if m in fold_scores]
        if not members:
            continue
        rk = {m: FoldRanker(fold_scores[m], cell_fold) for m in members}
        pct[ens] = np.full(n, np.nan)
        fold_scores[ens] = [None] * k
        for f in range(k):
            sc = np.mean([rk[m].all_cells(f) for m in members], axis=0)
            fold_scores[ens][f] = sc
            cells = np.flatnonzero(cell_fold == f)
            pct[ens][cells] = percentile_rank(sc[cells])
    return pct, fold_info, fold_scores


def full_fit(ctx: Context, specs, w_exp, event_rows, bg_rows, C=1.0, bg_tg_rows=None):
    """Operational maps: models fitted on all events; province-wide percentiles."""
    lr = _fit_lr(ctx.X, event_rows, bg_rows, C)
    lrs = _fit_lr(ctx.Xs, event_rows, bg_rows, C)
    w_lr = lr_weights(lr.std_coef, ctx.directions)
    extra = _fit_extra(ctx, specs, event_rows, bg_rows, bg_tg_rows, C)
    scores = score_all(ctx, specs, w_exp, lr, lrs, w_lr, extra)
    pct = {k: percentile_rank(v) for k, v in scores.items()}
    info = {"lr_std_coef": dict(zip(ctx.ids, map(float, lr.std_coef))),
            "lr_intercept": lr.intercept,
            "lrs_std_coef": dict(zip(ctx.ids, map(float, lrs.std_coef))),
            "w_lr": dict(zip(ctx.ids, map(float, w_lr)))}
    if "LRT" in extra:
        info["lrtg_std_coef"] = dict(zip(ctx.ids, map(float, extra["LRT"].std_coef)))
    if "LRL" in extra:
        info["lrl_std_coef"] = dict(zip(ctx.XL_names, map(float, extra["LRL"].std_coef)))
    if "LRB" in extra:
        info["lrb_std_coef"] = dict(zip(ctx.ids + [ctx.bias_name], map(float, extra["LRB"].std_coef)))
        info["w_lrb"] = dict(zip(ctx.ids, map(float, extra["w_lrb"])))
    return scores, pct, info


def area_auc(pct_values: np.ndarray, k: float):
    v = np.asarray(pct_values, float)
    return float(np.nanmean(v)), float(np.nanmean(v >= 1.0 - k))


DEFAULT_PAIRS = [("PROM-exp", "SAW-exp"), ("PROM-exp", "TOPSIS-exp"), ("PROM-exp", "B0-proposal"),
                 ("PROM-lr", "PROM-exp"), ("SAW-lr", "SAW-exp"), ("SAW-lr", "LR"), ("LR-S", "LR"),
                 ("PROM-exp", "LR"), ("PROM-crit", "PROM-exp"), ("LR-B", "LR"), ("LR-L", "LR"),
                 ("PROM-lrb", "PROM-exp"), ("PROM-lrb", "PROM-lr"), ("PROM-exp", "LR-B")]


def _block_ids(x, y, block_m):
    bx = np.floor(np.asarray(x, float) / block_m).astype(np.int64)
    by = np.floor(np.asarray(y, float) / block_m).astype(np.int64)
    return np.unique(np.column_stack([bx, by]), axis=0, return_inverse=True)[1].ravel()


def boyce_index(u, width: float = 0.1, step: float = 0.01) -> float:
    """Continuous Boyce index (Hirzel et al., 2006) of event percentiles ``u``.

    Percentiles are uniform over the evaluation background by construction (uniform
    or reporting-effort weighted), so the expected frequency in a moving window equals
    its width; the index is the Spearman correlation between the predicted-to-expected
    ratio and the window centre.
    """
    from scipy.stats import spearmanr
    u = np.asarray(u, float).ravel()
    u = u[np.isfinite(u)]
    if u.size < 5:
        return float("nan")
    c = np.arange(width / 2, 1 - width / 2 + 1e-9, step)
    pe = np.array([np.mean((u >= a - width / 2) & (u <= a + width / 2)) / width for a in c])
    if np.all(pe == pe[0]):
        return float("nan")
    return float(spearmanr(c, pe).statistic)


def two_stage(values: dict, blocks: np.ndarray, rng, n_boot: int, pairs, names, mc_rows=None,
              event_mask=None, mc_vals=None):
    """Two-stage uncertainty: spatial-block bootstrap of events x positional realisation.

    ``values[name]`` is the percentile map of a model.  In each replicate the
    spatial blocks containing events are resampled with replacement and one
    relocation realisation is drawn (if ``mc_rows`` is given; otherwise reported
    cells are used), so the interval reflects both event sampling and position.
    ``mc_vals[name]`` (realisations x events) gives the percentiles of the relocated
    positions directly, e.g. fold-consistent ones; it replaces ``values``/``mc_rows``.
    """
    n_ev = len(blocks)
    sel = np.arange(n_ev) if event_mask is None else np.flatnonzero(event_mask)
    ub = np.unique(blocks[sel])
    members = {b: sel[blocks[sel] == b] for b in ub}
    auc = np.empty((n_boot, len(names)))
    n_real = None if mc_vals is None else next(iter(mc_vals.values())).shape[0]
    for t in range(n_boot):
        bs = rng.choice(ub, size=len(ub), replace=True)
        ev = np.concatenate([members[b] for b in bs])
        if mc_vals is not None:
            r = rng.integers(n_real)
            for j, nm in enumerate(names):
                auc[t, j] = np.nanmean(mc_vals[nm][r, ev])
            continue
        if mc_rows is not None:
            rows = mc_rows[rng.integers(mc_rows.shape[0]), ev]
        else:
            rows = ev
        for j, nm in enumerate(names):
            auc[t, j] = np.nanmean(values[nm][rows])
    out_models = pd.DataFrame({"model": names, "auc_2s_mean": auc.mean(0),
                               "auc_2s_lo": np.percentile(auc, 2.5, 0), "auc_2s_hi": np.percentile(auc, 97.5, 0),
                               "p_best_2s": np.bincount(auc.argmax(1), minlength=len(names)) / n_boot})
    rows_p = []
    for a, b in pairs:
        if a in names and b in names:
            d = auc[:, names.index(a)] - auc[:, names.index(b)]
            rows_p.append({"model_a": a, "model_b": b, "delta_mean": float(d.mean()),
                           "delta_lo": float(np.percentile(d, 2.5)), "delta_hi": float(np.percentile(d, 97.5)),
                           "p_a_better": float((d > 0).mean())})
    return out_models, pd.DataFrame(rows_p)


def evaluate(ctx: Context, pct: dict, events: pd.DataFrame, cell_fold, cfg, rng, pop=None,
             fold_scores=None):
    """P1 / P2 metrics, fold variability, accuracy strata, P(best) and two-stage intervals.

    With ``fold_scores`` (from :func:`cross_fit`) relocated positions are evaluated
    fold-consistently: by the model of the event's test fold and against the
    background of that fold, wherever the relocation falls.  The unconstrained values
    (percentile of the cell that contains the relocated position, whatever its fold)
    are kept for comparison.
    """
    vcfg = cfg["validation"]
    topk = float(vcfg.get("top_area_fraction", 0.2))
    rows = events["row"].to_numpy()
    ev_fold = cell_fold[rows]
    names = list(pct)
    rankers = ({nm: FoldRanker(fold_scores[nm], cell_fold) for nm in names}
               if fold_scores is not None else None)
    # ---- P1
    p1 = []
    for nm in names:
        auc, cap = area_auc(pct[nm][rows], topk)
        fold_aucs = [np.nanmean(pct[nm][rows[ev_fold == f]]) for f in np.unique(ev_fold)]
        p1.append({"model": nm, "auc_P1": auc, "capture_P1": cap,
                   "auc_P1_fold_sd": float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else np.nan,
                   "auc_P1_fold_min": float(np.min(fold_aucs)),
                   "auc_P1_fold_max": float(np.max(fold_aucs)),
                   "cbi_P1": boyce_index(pct[nm][rows])})
    # ---- P2 (positional Monte Carlo)
    n_real = int(vcfg.get("mc_realizations", 200))
    mc_rows, fallback = sample_in_disks(ctx.grid, events["x_m"].to_numpy(), events["y_m"].to_numpy(),
                                        events["accuracy_km"].to_numpy() * 1000.0, rng, n_real)
    lohi = {nm: rankers[nm].index(ev_fold, mc_rows) for nm in names} if rankers else None
    mc_vals = {nm: (rankers[nm].pct(ev_fold, *lohi[nm]) if rankers else pct[nm][mc_rows]) for nm in names}
    mc_auc = np.column_stack([np.nanmean(mc_vals[nm], axis=1) for nm in names])
    mc_cap = np.column_stack([np.nanmean(mc_vals[nm] >= 1.0 - topk, axis=1) for nm in names])
    best = np.argmax(mc_auc, axis=1)
    p_best = np.bincount(best, minlength=len(names)) / n_real
    summary = pd.DataFrame(p1)
    summary["auc_P2_mean"] = mc_auc.mean(axis=0)
    summary["auc_P2_lo"] = np.percentile(mc_auc, 2.5, axis=0)
    summary["auc_P2_hi"] = np.percentile(mc_auc, 97.5, axis=0)
    summary["capture_P2_mean"] = mc_cap.mean(axis=0)
    summary["p_best_P2"] = p_best
    summary["delta_auc_P2_minus_P1"] = summary["auc_P2_mean"] - summary["auc_P1"]
    summary["rank_P1"] = summary["auc_P1"].rank(ascending=False, method="min").astype(int)
    summary["rank_P2"] = summary["auc_P2_mean"].rank(ascending=False, method="min").astype(int)
    summary["cbi_P2"] = [boyce_index(mc_vals[nm]) for nm in names]
    cross = cell_fold[mc_rows] != ev_fold[None, :]
    if rankers:
        summary["auc_P2_mean_unconstrained"] = [float(np.nanmean(pct[nm][mc_rows])) for nm in names]
    # ---- target-group AUC: background in proportion to reporting effort (population)
    tg = None
    mc_vals_tg = None
    wt = None
    if pop is not None and vcfg.get("target_group_evaluation", True):
        g = float(vcfg.get("target_group_gamma", 1.0))
        wt = (np.clip(np.nan_to_num(np.asarray(pop, float)), 0, None) + 1.0) ** g
        tg = {nm: within_fold_weighted_percentiles(pct[nm], cell_fold, wt) for nm in names}
        mc_vals_tg = {nm: (rankers[nm].pct(ev_fold, *lohi[nm], weights=wt) if rankers else tg[nm][mc_rows])
                      for nm in names}
        tg_mc = np.column_stack([np.nanmean(mc_vals_tg[nm], axis=1) for nm in names])
        summary["auc_TG_P1"] = [float(np.nanmean(tg[nm][rows])) for nm in names]
        summary["auc_TG_P2_mean"] = tg_mc.mean(axis=0)
        summary["auc_TG_P2_lo"] = np.percentile(tg_mc, 2.5, axis=0)
        summary["auc_TG_P2_hi"] = np.percentile(tg_mc, 97.5, axis=0)
        summary["p_best_TG_P2"] = np.bincount(tg_mc.argmax(1), minlength=len(names)) / n_real
        summary["capture_TG_P2_mean"] = [float(np.nanmean(mc_vals_tg[nm] >= 1.0 - topk)) for nm in names]
        summary["cbi_TG_P2"] = [boyce_index(mc_vals_tg[nm]) for nm in names]
        if rankers:
            summary["auc_TG_P2_mean_unconstrained"] = [float(np.nanmean(tg[nm][mc_rows])) for nm in names]
    # ---- accuracy strata (P1)
    bins = [float(b) for b in vcfg.get("accuracy_bins_km", [0, 1, 5, 10, 1e9])]
    # exclusive bins: "<= 1 km", "1-5 km", "5-10 km", "> 10 km"
    labels = [(f"<= {bins[1]:g} km" if i == 0 else
               f"> {bins[i]:g} km" if bins[i + 1] >= 1e8 else f"{bins[i]:g}\u2013{bins[i + 1]:g} km")
              for i in range(len(bins) - 1)]
    stratum = pd.cut(events["accuracy_km"], bins=bins, labels=labels, include_lowest=True)
    strata = []
    for lab in labels:
        m = (stratum == lab).to_numpy()
        if m.sum() == 0:
            continue
        for nm in names:
            auc, cap = area_auc(pct[nm][rows[m]], topk)
            strata.append({"stratum": lab, "n_events": int(m.sum()), "model": nm,
                           "auc_P1": auc, "capture_P1": cap,
                           **({"auc_TG_P1": float(np.nanmean(tg[nm][rows[m]]))} if tg is not None else {})})
    # ---- per-event table (P1)
    per_event = pd.DataFrame({"event_uid": events["event_uid"], "fold": ev_fold,
                              "accuracy_km": events["accuracy_km"],
                              "share_relocations_outside_fold": cross.mean(axis=0)})
    for nm in names:
        per_event[nm] = pct[nm][rows]
    mc_table = pd.DataFrame(mc_auc, columns=names)
    mc_table.insert(0, "realisation", np.arange(n_real))

    # ---- two-stage intervals (spatial-block bootstrap x relocation) and paired differences
    n_boot = int(vcfg.get("bootstrap_replicates", 1000))
    blocks = _block_ids(events["x_m"], events["y_m"], float(vcfg.get("block_size_km", 25)) * 1000.0)
    pairs = [tuple(p) for p in vcfg.get("pairs", DEFAULT_PAIRS)]
    ts_models, ts_pairs = two_stage(pct, blocks, rng, n_boot, pairs, names, mc_vals=mc_vals)
    summary = summary.merge(ts_models, on="model")
    ts_pairs.insert(0, "scope", "all events, P2 uniform")
    strata_pairs = []
    acc = events["accuracy_km"].to_numpy()
    for lab in labels:
        m = (stratum == lab).to_numpy()
        if m.sum() < 5:
            continue
        sm, sp = two_stage({k: v[rows] for k, v in pct.items()}, blocks, rng, n_boot, pairs, names,
                           mc_rows=None, event_mask=m)
        sp.insert(0, "scope", f"stratum {lab}, P1")
        strata_pairs.append(sp)
        for _, r in sm.iterrows():
            strata.append({"stratum": lab, "n_events": int(m.sum()), "model": r["model"],
                           "auc_2s_lo": r["auc_2s_lo"], "auc_2s_hi": r["auc_2s_hi"], "_ci": True})
    pairs_table = pd.concat([ts_pairs] + strata_pairs, ignore_index=True)
    st = pd.DataFrame(strata)
    if "_ci" in st:
        ci = st[st["_ci"] == True][["stratum", "model", "auc_2s_lo", "auc_2s_hi"]]   # noqa: E712
        st = st[st["_ci"] != True].drop(columns=["_ci", "auc_2s_lo", "auc_2s_hi"], errors="ignore")  # noqa: E712
        st = st.merge(ci, on=["stratum", "model"], how="left")

    # ---- sensitivity of P2 to the relocation prior and to very large radii
    prior_rows = []

    def _p2_rows(label, vals, mask=None):
        cols = np.arange(len(rows)) if mask is None else np.flatnonzero(mask)
        a = np.column_stack([np.nanmean(vals[nm][:, cols], axis=1) for nm in names])
        bestp = np.bincount(a.argmax(1), minlength=len(names)) / a.shape[0]
        for j, nm in enumerate(names):
            prior_rows.append({"prior": label, "n_events": int(len(cols)), "model": nm,
                               "auc_P2_mean": float(a[:, j].mean()), "auc_P2_lo": float(np.percentile(a[:, j], 2.5)),
                               "auc_P2_hi": float(np.percentile(a[:, j], 97.5)), "p_best": float(bestp[j])})
    _p2_rows("uniform disk", mc_vals)
    max_r = float(vcfg.get("max_radius_sensitivity_km", 10))
    _p2_rows(f"uniform disk, radius <= {max_r:g} km", mc_vals, acc <= max_r)
    if pop is not None and "population" in vcfg.get("p2_priors", ["uniform", "population"]):
        pw = sample_cells_weighted(ctx.grid, events["x_m"].to_numpy(), events["y_m"].to_numpy(),
                                   acc * 1000.0, pop, rng, n_real)
        pw_vals = {nm: (rankers[nm].pct(ev_fold, *rankers[nm].index(ev_fold, pw)) if rankers else pct[nm][pw])
                   for nm in names}
        _p2_rows("population-weighted", pw_vals)
    # two-stage intervals of the target-group AUC (drawn last: earlier results keep their streams)
    if tg is not None:
        tgm, tgp = two_stage(tg, blocks, rng, n_boot, pairs, names, mc_vals=mc_vals_tg)
        tgm = tgm.rename(columns={"auc_2s_mean": "auc_TG_2s_mean", "auc_2s_lo": "auc_TG_2s_lo",
                                  "auc_2s_hi": "auc_TG_2s_hi", "p_best_2s": "p_best_TG_2s"})
        summary = summary.merge(tgm, on="model")
        tgp.insert(0, "scope", "all events, P2 uniform, target-group AUC")
        pairs_table = pd.concat([pairs_table, tgp], ignore_index=True)
    return {"summary": summary, "strata": st, "per_event": per_event,
            "mc_auc": mc_table, "mc_fallback_rate": fallback, "pairs": pairs_table, "mc_rows": mc_rows,
            "p2_priors": pd.DataFrame(prior_rows), "mc_vals": mc_vals, "mc_vals_tg": mc_vals_tg,
            "rankers": rankers, "tg_weights": wt, "blocks": blocks,
            "share_relocations_outside_fold": float(cross.mean())}


def within_fold_weighted_percentiles(score: np.ndarray, cell_fold: np.ndarray, weights) -> np.ndarray:
    out = np.empty_like(np.asarray(score, float))
    w = np.asarray(weights, float)
    for f in np.unique(cell_fold):
        m = cell_fold == f
        out[m] = weighted_percentile_rank(score[m], w[m])
    return out


def within_fold_percentiles(score: np.ndarray, cell_fold: np.ndarray) -> np.ndarray:
    out = np.empty_like(np.asarray(score, float))
    for f in np.unique(cell_fold):
        m = cell_fold == f
        out[m] = percentile_rank(score[m])
    return out


def promethee_threshold_sensitivity(ctx: "Context", w, event_rows, cell_fold, settings, mc_rows=None):
    """PROMETHEE II with expert weights for a grid of (q, p) thresholds.

    Shows where outranking departs from weighted summation: Spearman rank
    correlation with SAW over all cells and area-based AUC (within-fold
    percentiles, P1 and, if given, P2).  Each setting needs one exact flow
    evaluation of every criterion, which the O(m n log n) algorithm makes cheap.
    """
    import time
    from scipy.stats import spearmanr
    from .mcdm import promethee_thresholds
    saw = ctx.R @ check_weights(w)
    rows = []
    for qf, pf in settings:
        t0 = time.perf_counter()
        q, p = promethee_thresholds(ctx.X, qf, pf)
        phi = Promethee(ctx.X, ctx.directions, q, p).net_flow(w)
        sec = time.perf_counter() - t0
        u = within_fold_percentiles(phi, cell_fold)
        r = {"q_frac": qf, "p_frac": pf, "seconds": sec,
             "spearman_vs_SAW": float(spearmanr(phi, saw).statistic),
             "auc_P1": float(np.mean(u[event_rows]))}
        if mc_rows is not None:
            k = int(cell_fold.max()) + 1
            rk = FoldRanker([phi] * k, cell_fold)
            evf = cell_fold[event_rows]
            r["auc_P2_mean"] = float(np.nanmean(rk.pct(evf, *rk.index(evf, mc_rows))))
        rows.append(r)
    return pd.DataFrame(rows)
