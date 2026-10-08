"""Criterion weighting schemes.

* expert   : weights supplied in the configuration (knowledge-driven)
* entropy  : Shannon-entropy weights (label-free, data dispersion)
* critic   : CRITIC weights (Diakoulaki et al., 1995; label-free)
* lr       : |standardised logistic-regression coefficients|, fitted on the
             training folds only (label-dependent)
* dirichlet: random weight vectors centred on a reference vector, used for
             Monte Carlo sensitivity analysis.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .mcdm import check_weights


def expert_weights(ids: Sequence[str], spec: Mapping[str, float]) -> np.ndarray:
    missing = [i for i in ids if i not in spec]
    if missing:
        raise KeyError(f"expert weights missing for criteria: {missing}")
    return check_weights([float(spec[i]) for i in ids])


def entropy_weights(R: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """R: (n, m) min-max normalised criteria in [0, 1]."""
    R = np.asarray(R, float) + eps
    P = R / R.sum(axis=0)
    n = R.shape[0]
    e = -(P * np.log(P)).sum(axis=0) / np.log(n)
    d = 1.0 - e
    if d.sum() <= 0:
        return np.full(R.shape[1], 1.0 / R.shape[1])
    return d / d.sum()


def critic_weights(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, float)
    sd = R.std(axis=0, ddof=1)
    with np.errstate(invalid="ignore"):
        rho = np.corrcoef(R, rowvar=False)
    rho = np.nan_to_num(rho, nan=0.0)
    c = sd * (1.0 - rho).sum(axis=0)
    if c.sum() <= 0:
        return np.full(R.shape[1], 1.0 / R.shape[1])
    return c / c.sum()


def lr_weights(std_coef: np.ndarray, directions=None) -> np.ndarray:
    """Weights from standardised LR coefficients.

    With ``directions`` given, only coefficients whose sign agrees with the
    assumed criterion direction contribute (beta_j * s_j clipped at zero, with
    s_j = +1 for benefit and -1 for cost), so that data-driven weights never
    reverse the direction used by the MCDM aggregation.
    """
    b = np.asarray(std_coef, float)
    if directions is None:
        a = np.abs(b)
    else:
        s = np.array([1.0 if d == "benefit" else -1.0 for d in directions])
        a = np.clip(b * s, 0.0, None)
    if a.sum() <= 0:
        return np.full(a.size, 1.0 / a.size)
    return a / a.sum()


def dirichlet_draws(center: np.ndarray, kappa: float, n: int,
                    rng: np.random.Generator) -> np.ndarray:
    """n weight vectors ~ Dirichlet(kappa * center); E[w] = center."""
    c = check_weights(center)
    c = np.maximum(c, 1e-6)
    return rng.dirichlet(kappa * c / c.sum(), size=n)
