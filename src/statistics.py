"""Seed-level inference and finite-horizon recovery estimands."""

import numpy as np
import pandas as pd
from scipy.stats import t

METRICS = ["coverage", "worst_group", "ece", "gap", "raroc", "shortfall"]
SHOCKS = [(12, 17), (33, 40)]


def intervals(rows, keys, columns):
    # Reduce each independent path first. Correlated months are not replicates.
    seeds = rows.groupby([*keys, "seed"])[columns].mean()
    group = seeds.groupby(keys)
    means = group.mean()
    count = group.count()
    if (count < 2).to_numpy().any():
        raise ValueError("At least two independent seeds required")
    half = group.sem() * t.ppf(0.975, count - 1)
    return means, half


def recovery(feedback):
    rows = []
    for (seed, delay, proxy), frame in feedback.groupby(["seed", "delay", "proxy"]):
        for start, end in SHOCKS:
            period = frame.set_index("month").loc[list(range(start, end + 1))]
            hit = period.coverage.to_numpy() >= 0.9
            # Time until the second consecutive qualifying observation.
            confirmations = np.flatnonzero(hit[1:] & hit[:-1]) + 1
            rows.append(
                dict(
                    seed=seed,
                    delay=delay,
                    proxy=proxy,
                    onset=start,
                    wait=confirmations[0] if confirmations.size else len(hit),
                    censored=not confirmations.size,
                )
            )
    return pd.DataFrame(rows)


def aggregate(sweep):
    eo = sweep[["tpr_gap", "fpr_gap"]].max(axis=1)
    rows = sweep.assign(
        disparity=np.where(sweep.fairness == "equalized_odds", eo, sweep.gap)
    )
    keys = ["fairness", "target"]
    rows = rows.groupby(keys + ["epsilon"], as_index=False)[
        ["gap", "tpr_gap", "fpr_gap", "disparity", "coverage", "raroc", "forecast"]
    ].mean()
    rows = rows.sort_values(
        keys + ["disparity", "raroc"], ascending=[True, True, True, False]
    )
    rows["efficient"] = rows.groupby(keys).raroc.transform(
        lambda v: v > v.cummax().shift(fill_value=-float("inf"))
    )
    return rows
