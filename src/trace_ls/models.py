"""Data-driven susceptibility model: presence-background logistic regression."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class LogitModel:
    """L2-regularised logistic regression on standardised criteria.

    ``decision`` returns the linear predictor (log-odds up to the class-weight
    offset), which is used for ranking; probabilities are not interpreted as
    calibrated occurrence probabilities in a presence-background design.
    """

    def __init__(self, C: float = 1.0, class_weight="balanced", max_iter: int = 5000):
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=C, class_weight=class_weight, max_iter=max_iter,
                                      solver="lbfgs")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogitModel":
        Z = self.scaler.fit_transform(X)
        self.clf.fit(Z, y)
        return self

    def decision(self, X: np.ndarray) -> np.ndarray:
        return self.clf.decision_function(self.scaler.transform(X))

    @property
    def std_coef(self) -> np.ndarray:
        return self.clf.coef_.ravel().copy()

    @property
    def intercept(self) -> float:
        return float(self.clf.intercept_[0])
