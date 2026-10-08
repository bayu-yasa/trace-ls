"""Monte Carlo weight-uncertainty analysis (cell and regency level)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .mcdm import percentile_rank
from .priority import aggregate_units, rank_units
from .weights import dirichlet_draws


def weight_monte_carlo(ctx, w_center, event_rows, cfg, rng, unit_codes=None, pop=None,
                       lr_pct=None, cell_area_km2=None, unit_names=None):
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
        for d in range(n_draws):
            pcts = []
            for f in fams:
                pc = percentile_rank(ctx.mcdm_score(f, W[d]))
                sums[f] += pc
                sq[f] += pc * pc
                top[f] += pc >= 1.0 - topk
                auc_rows.append({"kappa": kappa, "draw": d, "family": f,
                                 "auc_P1_provincewide": float(pc[event_rows].mean()),
                                 "capture_P1": float((pc[event_rows] >= 1.0 - topk).mean())})
                pcts.append(pc)
            if do_units:
                # fixed (weight-independent) members of the hazard ensemble, e.g. LR-B
                fixed = [] if lr_pct is None else (list(lr_pct) if isinstance(lr_pct, (list, tuple)) else [lr_pct])
                comp = pcts + fixed
                hz = percentile_rank(np.mean(comp, axis=0))
                ind = aggregate_units(unit_codes, hz, pop, cell_area_km2, topk,
                                      keep_units=set(unit_names or {}) or None)
                if unit_names is not None:
                    ind["unit_name"] = ind["unit"].map(unit_names)
                rk = rank_units(ind, cfg["priority"]["criteria"], cfg["priority"].get("promethee"))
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
