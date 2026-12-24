"""Binary prediction sets. Columns index non-default and default."""

from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import LogisticRegression


def scores(p, y):
    return np.where(y == 1, 1 - p, p)


def threshold(cal, alpha):
    # Extended range implements full/empty sets for integral feedback.
    if alpha >= 1:
        return -np.inf
    k = int(np.ceil((len(cal) + 1) * (1 - alpha)))
    if k > len(cal):
        return np.inf
    return np.partition(cal, k - 1)[k - 1]


def split(cal, p, alpha=0.1):
    return np.column_stack([p, 1 - p]) <= threshold(cal, alpha)


def mondrian(cal, groups, p, target, alpha=0.1):
    result = np.empty((len(p), 2), bool)
    for group in np.unique(target):
        mask = target == group
        result[mask] = split(cal[groups == group], p[mask], alpha)
    return result


def density_ratio(source, target):
    features = np.vstack([source, target])
    domain = np.repeat([0, 1], [len(source), len(target)])
    model = LogisticRegression(max_iter=500).fit(features, domain)
    odds = np.exp(np.clip(model.decision_function(features), -20, 20))
    return np.split(odds * len(source) / len(target), [len(source)])


def weighted(cal, p, w, test_w, alpha=0.1):
    """Include a separate atom at infinity for each target point."""
    if not (
        np.all(np.isfinite(w) & (w > 0)) and np.all(np.isfinite(test_w) & (test_w > 0))
    ):
        raise ValueError("Weights must be positive and finite")
    order = np.argsort(cal)
    cumulative = np.cumsum(w[order])
    indices = np.searchsorted(cumulative, (1 - alpha) * (cumulative[-1] + test_w))
    q = np.r_[cal[order], np.inf][indices]
    return np.column_stack([p, 1 - p]) <= q[:, None]


def weighted_mondrian(cal, groups, p, target, source_x, target_x, alpha=0.1):
    result = np.ones((len(p), 2), bool)
    for group in np.unique(target):
        i, j = groups == group, target == group
        if i.any():
            weights = density_ratio(source_x[i], target_x[j])
            result[j] = weighted(cal[i], p[j], *weights, alpha)
    return result


@dataclass
class ACI:
    target: float = 0.1
    gamma: float = 0.35
    alpha: float = 0.1

    def update(self, error):
        self.alpha += self.gamma * (self.target - error)


def crc_threshold(p, y, severity, budget):
    """Smallest default inclusion threshold meeting corrected calibration risk."""
    if not 0 < budget < 1 or np.any((severity < 0) | (severity > 1)):
        raise ValueError("Expected normalized loss and interior budget")
    order = np.argsort(1 - p)
    loss = (severity * y)[order]
    residual = np.r_[loss.sum(), loss.sum() - np.cumsum(loss)]
    valid = np.flatnonzero((residual + 1) / (len(p) + 1) <= budget)
    if not len(valid):
        return 1.0
    return np.r_[0, 1 - p[order]][valid[0]]


@dataclass
class OnlineCRC:
    """Integral online update for bounded, missed default loss."""

    q: float
    budget: float = 0.035
    gamma: float = 3.0

    def update(self, p, y, severity):
        loss = np.mean(severity * y * ((1 - p) > self.q))
        self.q = max(0.0, self.q + self.gamma * (loss - self.budget))
        return loss
