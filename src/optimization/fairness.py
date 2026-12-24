"""Linear rate contrasts on all applicants or soft outcome strata."""

import numpy as np


def contrasts(groups, p, fairness):
    if fairness == "demographic_parity":
        strata = [np.ones(len(p))]
    elif fairness == "equalized_odds":
        strata = [1 - p, p]
    else:
        raise ValueError(f"Unknown fairness metric {fairness}")
    rows = []
    for weight in strata:
        a, b = weight * (groups == 0), weight * (groups == 1)
        if min(a.sum(), b.sum()) <= 0:
            raise ValueError("Empty group or outcome stratum")
        rows.append(a / a.sum() - b / b.sum())
    return np.array(rows)


def odds_gaps(x, groups, p):
    return np.abs(contrasts(groups, p, "equalized_odds") @ x)
