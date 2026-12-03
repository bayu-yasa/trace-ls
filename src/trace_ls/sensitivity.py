"""Monte Carlo weight-uncertainty analysis (cell and regency level)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .mcdm import percentile_rank
from .priority import aggregate_units, rank_units
from .weights import dirichlet_draws


def weight_monte_carlo(ctx, w_center, event_rows, cfg, rng, unit_codes=None, pop=None,
                       lr_pct=None, cell_area_km2=None, unit_names=None, cell_fold=None,
                       mc_rows=None, tg_weights=None, hz_families=None):
    """Dirichlet Monte Carlo on the expert weights.

    For every draw and MCDM family the map is evaluated as in the validation step:
    within-fold percentiles, events at reported cells (P1) and relocated within their
    accuracy disks (P2), against a uniform and a reporting-effort (target-group)
    background, so that weight uncertainty is judged by the same protocol as the
    configurations.  ``hz_families`` are the weight-dependent members of the hazard
    ensemble; ``lr_pct`` its fixed (e.g. bias-controlled LR) members.
    """
    from .validation import FoldRanker
    scfg = cfg["sensitivity"]
    topk = float(cfg["validation"].get("top_area_fraction", 0.2))
    fams = scfg.get("families", ["SAW", "TOPSIS", "PROM"])
    n_draws = int(scfg.get("n_draws", 500))
    kappas = scfg.get("kappas", [10, 50])
    unit_kappa = scfg.get("unit_kappa", kappas[-1])
    n = ctx.X.shape[0]
    cell_rows, auc_rows, unit_rank_rows = [], [], []
    cell_stats = {}
    for kappa in kappas:
        W = dirichlet_draws(w_center, kappa, n_draws, rng)
        sums = {f: np.zeros(n) for f in fams}
        sq = {f: np.zeros(n) for f in fams}
        top = {f: np.zeros(n) for f in fams}
        do_units = unit_codes is not None and kappa == unit_kappa
        evf = None if cell_fold is None else cell_fold[event_rows]
        k = None if cell_fold is None else int(cell_fold.max()) + 1
        for d in range(n_draws):
            pcts = {}
            for f in fams:
                sc = ctx.mcdm_score(f, W[d])
                pc = percentile_rank(sc)
                sums[f] += pc
                sq[f] += pc * pc
                top[f] += pc >= 1.0 - topk
                row = {"kappa": kappa, "draw": d, "family": f,
                       "auc_P1_provincewide": float(pc[event_rows].mean()),
                       "capture_P1": float((pc[event_rows] >= 1.0 - topk).mean())}
                if cell_fold is not None:
                    frk = FoldRanker([sc] * k, cell_fold)
                    row["auc_P1"] = float(np.nanmean(frk.pct(evf, *frk.index(evf, event_rows[None, :]))))
                    if mc_rows is not None:
                        lo, hi = frk.index(evf, mc_rows)
                        row["auc_P2"] = float(np.nanmean(frk.pct(evf, lo, hi)))
                        if tg_weights is not None:
                            row["auc_TG_P2"] = float(np.nanmean(frk.pct(evf, lo, hi, weights=tg_weights)))
                auc_rows.append(row)
                pcts[f] = pc
            if do_units:
                # fixed (weight-independent) members of the hazard ensemble, e.g. LR-B
                fixed = [] if lr_pct is None else (list(lr_pct) if isinstance(lr_pct, (list, tuple)) else [lr_pct])
                comp = [pcts[f] for f in (hz_families or fams)] + fixed
                hz = percentile_rank(np.mean(comp, axis=0))
                ind = aggregate_units(unit_codes, hz, pop, cell_area_km2, topk,
                                      keep_units=set(unit_names or {}) or None)
                if unit_names is not None:
                    ind["unit_name"] = ind["unit"].map(unit_names)
                rk = rank_units(ind, cfg["priority"]["criteria"], cfg["priority"].get("promethee"),
                                method=cfg["priority"].get("method", "PROM"))
                for _, r in rk.iterrows():
                    unit_rank_rows.append({"draw": d, "unit": r["unit"], "rank": int(r["rank"])})
        for f in fams:
            mean = sums[f] / n_draws
            sd = np.sqrt(np.maximum(sq[f] / n_draws - mean**2, 0))
            cell_stats[(kappa, f)] = {"mean_pct": mean, "sd_pct": sd, "p_top": top[f] / n_draws}
    auc = pd.DataFrame(auc_rows)
    unit_ranks = pd.DataFrame(unit_rank_rows)
    return cell_stats, auc, unit_ranks


def summarise_unit_ranks(unit_ranks: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    if unit_ranks.empty:
        return unit_ranks
    g = unit_ranks.groupby("unit")["rank"]
    out = pd.DataFrame({
        "rank_median": g.median(),
        "rank_p2_5": g.quantile(0.025),
        "rank_p97_5": g.quantile(0.975),
        f"p_top{top_n}": g.apply(lambda r: float((r <= top_n).mean())),
    }).reset_index()
    return out.sort_values("rank_median").reset_index(drop=True)
