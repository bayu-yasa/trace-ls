"""Construction of the criterion matrix from the exported analysis grid."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MISSING_SENTINEL = -9999.0


@dataclass
class CriteriaSet:
    ids: list
    labels: list
    directions: list
    X: np.ndarray                       # (n_valid_cells, m)
    valid: np.ndarray                   # boolean mask over grid rows
    notes: dict = field(default_factory=dict)


def _clean(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").astype(float)
    return s.where(s > MISSING_SENTINEL + 0.5)


def landcover_score(grid: pd.DataFrame, prefix: str, scores: dict) -> pd.Series:
    """Area-weighted class score: sum_k f_k s_k / sum_k f_k."""
    num = pd.Series(0.0, index=grid.index)
    den = pd.Series(0.0, index=grid.index)
    used = []
    for code, sc in scores.items():
        col = f"{prefix}{code}"
        if col not in grid.columns:
            continue
        f = _clean(grid[col]).fillna(0.0).clip(0, 1)
        num += f * float(sc)
        den += f
        used.append(col)
    if not used:
        raise KeyError(f"no land-cover fraction columns with prefix {prefix!r} found")
    return (num / den.where(den > 0)).rename("landcover")


def build_criteria(grid: pd.DataFrame, cfg: dict) -> CriteriaSet:
    """Build the (cells x criteria) matrix described in ``cfg['criteria']``."""
    cols, ids, labels, dirs = {}, [], [], []
    notes = {}
    # study-area mask: water cells and (optionally) cells outside every administrative unit
    base = np.ones(len(grid), bool)
    water_col = cfg.get("water_fraction_column")
    if water_col and water_col in grid.columns:
        wf = _clean(grid[water_col]).fillna(0.0)
        thr = float(cfg.get("max_water_fraction", 0.5))
        base &= (wf <= thr).to_numpy()
        notes["water_mask"] = f"cells with {water_col} > {thr} excluded"
    unit_col = cfg.get("study_area_unit_column")
    if unit_col and unit_col in grid.columns:
        inside = _clean(grid[unit_col]).ge(0).fillna(False).to_numpy()
        notes["unit_mask"] = (f"{int((base & ~inside).sum())} non-water cells outside every "
                              f"administrative unit ({unit_col}) excluded")
        base &= inside
    for c in cfg["criteria"]:
        cid = c["id"]
        kind = c.get("type", "column")
        if kind == "landcover_score":
            v = landcover_score(grid, c.get("fractions_prefix", "lc_"),
                                {int(k): v for k, v in c["scores"].items()})
            notes[cid] = "area-weighted WorldCover class score"
        else:
            col = c["column"]
            v = _clean(grid[col]) if col in grid.columns else pd.Series(np.nan, index=grid.index)
            min_valid = float(c.get("min_valid_fraction", 0.95))
            frac = float(v[base].notna().mean())   # coverage within the study area
            if frac < min_valid and c.get("fallback_column"):
                fb = c["fallback_column"]
                notes[cid] = (f"primary column {col!r} valid for {frac:.1%} of cells "
                              f"(< {min_valid:.0%}); fallback {fb!r} used")
                v = _clean(grid[fb])
                col = fb
            else:
                notes[cid] = f"column {col!r} ({frac:.1%} valid)"
            if c.get("transform") == "log1p":
                v = np.log1p(v.clip(lower=0))
        cols[cid] = v
        ids.append(cid)
        labels.append(c.get("label", cid))
        dirs.append(c.get("direction", "benefit"))
    frame = pd.DataFrame(cols)
    complete = frame.notna().all(axis=1).to_numpy()
    notes["n_cells_incomplete_in_area"] = int((base & ~complete).sum())
    valid = base & complete
    notes["n_cells_total"] = int(len(grid))
    notes["n_cells_valid"] = int(valid.sum())
    return CriteriaSet(ids, labels, dirs, frame.to_numpy(float)[valid], valid, notes)


def proposal_class_scores(grid: pd.DataFrame, crit: CriteriaSet, cfg: dict) -> tuple:
    """Class-based weighted overlay of the dissertation proposal (baseline B0).

    Returns (score, used_ids, weights).  Slope classes are defined in percent
    rise; precipitation in mm/yr; land cover and material use their class
    scores.  Each factor score is divided by its maximum class score (SAW
    benefit normalisation) before weighting.
    """
    spec = cfg["proposal_scheme"]
    idx = {cid: j for j, cid in enumerate(crit.ids)}
    parts, weights, used = [], [], []
    for cid, w in spec["weights"].items():
        x = crit.X[:, idx[cid]]
        if cid in spec.get("class_scores", {}):
            # the baseline keeps its own class scores (e.g. the proposal's land-cover scores)
            # even when the MCDA criterion uses a different scheme
            cs = spec["class_scores"][cid]
            table = {int(k): float(v) for k, v in cs["scores"].items()}
            sc = landcover_score(grid, cs.get("fractions_prefix", "lc_"), table).to_numpy(float)
            top = float(max(table.values()))
        elif cid in spec.get("classes", {}):
            breaks = spec["classes"][cid]
            if spec.get("slope_in_percent", True) and cid == spec.get("slope_id", "slope"):
                x = np.tan(np.deg2rad(x)) * 100.0
            los = np.array([b[0] for b in breaks], float)
            vals = np.array([b[2] for b in breaks], float)
            k = np.clip(np.digitize(x, los) - 1, 0, len(breaks) - 1)
            sc = vals[k]
            top = float(vals.max())
        elif cid in spec.get("tertile_classes", []):
            t1, t2 = np.nanpercentile(x, [100 / 3, 200 / 3])
            sc = np.where(x < t1, 1.0, np.where(x < t2, 2.0, 3.0))
            top = 3.0
        else:  # already a class score (e.g. land-cover or lithology score)
            sc = x
            top = float(spec.get("max_scores", {}).get(cid, np.nanmax(x)))
        parts.append(sc / (top if top > 0 else 1.0))
        weights.append(float(w))
        used.append(cid)
    W = np.asarray(weights) / np.sum(weights)
    return np.column_stack(parts) @ W, used, W
