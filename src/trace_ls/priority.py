"""Regency/city (ADM2) mitigation-priority ranking and external consistency checks."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .mcdm import Promethee, Topsis, minmax_normalise, percentile_rank, promethee_thresholds


def aggregate_units(adm_codes, hazard_pct, pop, cell_area_km2: float, top_frac: float,
                    keep_units=None):
    """Hazard and exposure indicators per administrative unit.

    Cells whose unit code is missing or negative (e.g. the -9999 no-data value of the
    Earth Engine export for cells not covered by any ADM2 polygon) are not aggregated;
    if ``keep_units`` is given, only those unit codes are kept.
    """
    df = pd.DataFrame({"unit": adm_codes, "h": hazard_pct, "pop": np.nan_to_num(pop)})
    u = pd.to_numeric(df["unit"], errors="coerce")
    ok = u.notna() & (u >= 0)
    if keep_units:
        ok &= u.isin(list(keep_units))
    df = df.loc[ok.to_numpy()]
    df["top"] = df["h"] >= 1.0 - top_frac
    df["pop_top"] = df["pop"] * df["top"]
    g = df.groupby("unit", sort=True)
    out = pd.DataFrame({
        "n_cells": g.size(),
        "H_mean": g["h"].mean(),
        "H_top": g["top"].mean(),
        "pop_total": g["pop"].sum(),
        "E_top": g["pop_top"].sum(),
    })
    out["area_km2"] = out["n_cells"] * cell_area_km2
    out["E_share"] = np.where(out["pop_total"] > 0, out["E_top"] / out["pop_total"], 0.0)
    return out.reset_index()


def rank_units(ind: pd.DataFrame, crit_cfg: list, prom_cfg: dict | None = None,
               method: str = "PROM") -> pd.DataFrame:
    """Unit priority by one MCDM method (default PROMETHEE II) on the unit indicators.

    SAW and TOPSIS scores are kept as a robustness check of the aggregation method;
    ``consensus`` (mean percentile of the three) is reported but not used for ranking.
    ``priority_score`` is the percentile of the ranking method's score.
    """
    prom_cfg = prom_cfg or {"q_frac": 0.0, "p_frac": 0.5}
    cols, dirs, w = [], [], []
    for c in crit_cfg:
        v = ind[c["id"]].to_numpy(float)
        if c.get("transform") == "log1p":
            v = np.log1p(np.clip(v, 0, None))
        cols.append(v)
        dirs.append(c.get("direction", "benefit"))
        w.append(float(c["weight"]))
    X = np.column_stack(cols)
    w = np.asarray(w) / np.sum(w)
    out = ind.copy()
    out["score_SAW"] = minmax_normalise(X, dirs, lo=0, hi=100) @ w
    R = minmax_normalise(X, dirs, lo=0, hi=100)
    out["score_TOPSIS"] = Topsis(R, ["benefit"] * R.shape[1], normalise="none").closeness(w)
    q, p = promethee_thresholds(X, prom_cfg.get("q_frac", 0.0), prom_cfg.get("p_frac", 0.5), 0, 100)
    out["score_PROM"] = Promethee(X, dirs, q, p).net_flow(w)
    for m in ("SAW", "TOPSIS", "PROM"):
        out[f"rank_{m}"] = out[f"score_{m}"].rank(ascending=False, method="min").astype(int)
    out["consensus"] = np.mean([percentile_rank(out[f"score_{m}"]) for m in ("SAW", "TOPSIS", "PROM")],
                               axis=0)
    method = method if method in ("SAW", "TOPSIS", "PROM") else "PROM"
    out["priority_score"] = percentile_rank(out[f"score_{method}"])
    out["rank"] = out[f"score_{method}"].rank(ascending=False, method="min").astype(int)
    t1, t2 = np.quantile(out["priority_score"], [1 / 3, 2 / 3])
    out["priority_class"] = np.where(out["priority_score"] > t2, "High",
                                     np.where(out["priority_score"] > t1, "Medium", "Low"))
    return out.sort_values("rank").reset_index(drop=True)


_KOTA = re.compile(r"\b(kota|city)\b", re.I)
_DROP = re.compile(r"\b(kabupaten|kab\.?|kota|city|regency|adm\.?)\b", re.I)


def name_key(name: str) -> str:
    """Normalised key that keeps the regency/city distinction when present."""
    s = str(name)
    kind = "kota" if _KOTA.search(s) else "kab"
    s = _DROP.sub(" ", s.lower())
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return f"{kind}:{s}"


def join_counts(units: pd.DataFrame, counts: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    name_col = cfg.get("name_column", "kabupaten_kota")
    count_col = cfg.get("count_column", "n_events")
    manual = {name_key(k): name_key(v) for k, v in (cfg.get("name_map") or {}).items()}
    off_col = cfg.get("offset_column")
    c = counts.copy()
    c["key"] = c[name_col].map(name_key).map(lambda k: manual.get(k, k))
    agg_cols = [count_col] + ([off_col] if off_col and off_col in c.columns else [])
    c = c.groupby("key", as_index=False)[agg_cols].sum()
    u = units.copy()
    u["key"] = u["unit_name"].map(name_key)
    # if the boundary names carry no regency/city marker, fall back to bare names
    if not u["key"].str.startswith("kota:").any():
        c["key"] = c["key"].str.replace("^kota:", "kab:", regex=True)
        c = c.groupby("key", as_index=False)[agg_cols].sum()
    dup = sorted(u.loc[u["key"].duplicated(keep=False), "unit_name"].astype(str))
    if dup:  # ambiguous names (e.g. regency and city with the same bare name): do not guess
        c = c[~c["key"].isin(set(u.loc[u["key"].duplicated(keep=False), "key"]))]
    j = u.merge(c, on="key", how="left")
    diag = {"units": int(len(u)), "matched": int(j[count_col].notna().sum()),
            "ambiguous_unit_names_left_unmatched": dup,
            "unmatched_units": sorted(u.loc[j[count_col].isna(), "unit_name"].astype(str)),
            "unused_count_keys": sorted(set(c["key"]) - set(u["key"]))}
    ren = {count_col: "recorded_events"}
    if off_col and off_col in j.columns:
        ren[off_col] = "exposure_units"
    return j.rename(columns=ren), diag


def ols_hc3(y, X):
    """OLS with HC3 heteroscedasticity-consistent standard errors."""
    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    omega = (resid / np.clip(1 - h, 1e-12, None)) ** 2
    cov = XtX_inv @ (X.T * omega) @ X @ XtX_inv
    se = np.sqrt(np.diag(cov))
    r2 = 1 - resid.var() / y.var() if y.var() > 0 else np.nan
    return beta, se, float(r2)


def poisson_glm(y, X, offset=None, max_iter: int = 100):
    """Poisson regression (log link) by IRLS with quasi-Poisson standard errors."""
    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    off = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(max(y.mean(), 1e-9)) - off.mean()
    for _ in range(max_iter):
        eta = X @ beta + off
        mu = np.exp(eta)
        z = eta - off + (y - mu) / mu
        W = mu
        XtW = X.T * W
        new = np.linalg.solve(XtW @ X, XtW @ z)
        if np.max(np.abs(new - beta)) < 1e-10:
            beta = new
            break
        beta = new
    mu = np.exp(X @ beta + off)
    n, k = X.shape
    phi = float(np.sum((y - mu) ** 2 / mu) / max(n - k, 1))       # dispersion (quasi-Poisson)
    cov = np.linalg.inv((X.T * mu) @ X) * phi
    with np.errstate(divide="ignore", invalid="ignore"):
        dev = 2 * np.sum(np.where(y > 0, y * np.log(y / mu), 0.0) - (y - mu))
        mu0 = np.exp(np.log(y.sum() / np.exp(off).sum()) + off)
        dev0 = 2 * np.sum(np.where(y > 0, y * np.log(y / mu0), 0.0) - (y - mu0))
    return {"beta": beta.tolist(), "se_quasi": np.sqrt(np.diag(cov)).tolist(), "dispersion": phi,
            "deviance_explained": float(1 - dev / dev0) if dev0 > 0 else float("nan")}


def external_check(ranked: pd.DataFrame, rng: np.random.Generator, n_boot: int = 2000) -> dict:
    """Rank agreement between priority and independently recorded events."""
    d = ranked.dropna(subset=["recorded_events"]).copy()
    if len(d) < 5:
        return {"n_units": int(len(d)), "note": "too few matched units"}
    d["density"] = d["recorded_events"] / d["area_km2"] * 1000.0
    score = "priority_score" if "priority_score" in d else "consensus"
    res = {"n_units": int(len(d)), "priority_column": score}
    for target in ("recorded_events", "density"):
        rho = spearmanr(d[score], d[target]).statistic
        boots = []
        n = len(d)
        for _ in range(n_boot):
            i = rng.integers(0, n, n)
            if np.unique(i).size < 4:
                continue
            boots.append(spearmanr(d[score].to_numpy()[i], d[target].to_numpy()[i]).statistic)
        boots = np.asarray(boots, float)
        res[f"spearman_{target}"] = float(rho)
        res[f"spearman_{target}_ci"] = [float(np.nanpercentile(boots, 2.5)),
                                        float(np.nanpercentile(boots, 97.5))]
    beta, se, r2 = ols_hc3(np.log1p(d["density"]),
                           np.column_stack([d["H_top"], np.log1p(d["E_top"])]))
    res["ols_log_density"] = {"terms": ["intercept", "H_top", "log1p_E_top"],
                              "beta": beta.tolist(), "se_hc3": se.tolist(), "r2": r2}
    # hazard beyond exposure: partial correlation of the hazard indicators with the
    # log density of recorded events, controlling for log population density
    def _resid(a, b):
        A = np.column_stack([np.ones(len(b)), b])
        return a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
    ly = np.log(d["density"].to_numpy(float))
    lpd = np.log(d["pop_total"].to_numpy(float) / d["area_km2"].to_numpy(float))
    part = {}
    for col in ("H_top", "H_mean"):
        if col in d:
            x = d[col].to_numpy(float)
            r = float(np.corrcoef(_resid(x, lpd), _resid(ly, lpd))[0, 1])
            boots = []
            for _ in range(n_boot):
                i = rng.integers(0, len(d), len(d))
                if np.unique(i).size < 5:
                    continue
                boots.append(np.corrcoef(_resid(x[i], lpd[i]), _resid(ly[i], lpd[i]))[0, 1])
            part[col] = {"r": r, "ci": [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))]}
    res["hazard_partial_log_density_given_log_pop_density"] = part
    # simple baselines: does the priority add anything over single indicators?
    base = {}
    for col in (score, "consensus", "H_top", "H_mean", "E_top", "pop_total", "area_km2", "mean_slope"):
        if col in d:
            base[col] = {t: float(spearmanr(d[col], d[t]).statistic) for t in ("recorded_events", "density")}
    res["baselines_spearman"] = base
    # count model with exposure offset (number of villages) when available
    if "exposure_units" in d and (d["exposure_units"] > 0).all():
        def z(v):
            v = np.asarray(v, float)
            return (v - v.mean()) / v.std(ddof=0)
        off = np.log(d["exposure_units"].to_numpy(float))
        res["poisson_counts"] = {
            "offset": "log(number of villages)",
            "priority_only": dict(terms=["intercept", f"z_{score}"],
                                  **poisson_glm(d["recorded_events"].to_numpy(float), z(d[score])[:, None], off)),
            "hazard_exposure": dict(terms=["intercept", "z_H_top", "z_log1p_E_top"],
                                    **poisson_glm(d["recorded_events"].to_numpy(float),
                                                  np.column_stack([z(d["H_top"]), z(np.log1p(d["E_top"]))]), off)),
        }
    return res
