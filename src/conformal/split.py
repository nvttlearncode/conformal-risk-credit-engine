import numpy as np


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
