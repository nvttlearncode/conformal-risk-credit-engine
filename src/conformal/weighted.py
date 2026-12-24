import numpy as np
from sklearn.linear_model import LogisticRegression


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
