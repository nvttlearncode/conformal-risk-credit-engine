"""Cross-sectional external validation with a shifted limit mix."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from src.data import public
from src.experiment import fit, nominal, metrics, save, MAX_LOSS
from src.conformal import (
    ACI,
    OnlineCRC,
    crc_threshold,
    scores,
    split,
    weighted_mondrian,
)
from src.optimization import select


def partition(frame, name):
    rng = np.random.default_rng(42)
    taiwan = name == "taiwan"
    amount = frame["LIMIT_BAL" if taiwan else "A5"]
    group = (frame.SEX == 2 if taiwan else frame.A9.isin(["A92", "A95"])).astype(int)
    # Deliberately enrich lower limits in the held-out sample.
    weight = np.where(amount <= amount.median(), 4.0, 1.0)
    size = len(frame)
    target = rng.choice(size, 3 * size // 10, replace=False, p=weight / weight.sum())
    source = rng.permutation(np.setdiff1d(np.arange(size), target))
    train, valid, cal = np.split(source, [size * 4 // 10, size * 5 // 10])
    x = frame.drop(columns=["default", "SEX" if taiwan else "A9"])
    encoded = pd.get_dummies(x, dtype=float)
    encoded = encoded.reindex(
        columns=pd.get_dummies(x.iloc[train], dtype=float).columns
    )
    features = list(encoded)
    encoded["group"] = group
    encoded["default"] = frame.default
    encoded["ead"] = 5000 + 10000 * np.minimum(
        amount / (2 * amount.iloc[train].median()), 1
    )
    encoded["lgd"] = 0.4
    encoded["margin"] = 0.065
    return encoded, features, (train, valid, cal, target), amount


def evaluate(name):
    frame = public(name, cache=".cache/uci")
    data, features, indices, amount = partition(frame, name)
    train, valid, cal, target = indices
    raw, platt, ensemble = fit(data.iloc[train], data.iloc[valid], features, epochs=600)
    calibration = data.iloc[cal]
    cp = platt(calibration)
    cy = calibration.default.to_numpy()
    scores_cal = scores(cp, cy)
    aci = ACI()
    crc = OnlineCRC(
        crc_threshold(
            cp, cy, (calibration.ead * calibration.lgd).to_numpy() / MAX_LOSS, 0.035
        )
    )
    scaler = StandardScaler().fit(data.iloc[train][features])
    source_x = scaler.transform(calibration[features])
    for batch, idx in enumerate(np.split(target, 5 if name == "taiwan" else 3), 1):
        test = data.iloc[idx]
        p = platt(test)
        g, y, ead, lgd, margin = [
            test[k].to_numpy() for k in ["group", "default", "ead", "lgd", "margin"]
        ]
        weighted = weighted_mondrian(
            scores_cal,
            calibration.group.to_numpy(),
            p,
            g,
            source_x,
            scaler.transform(test[features]),
        )
        adaptive = split(scores_cal, p, aci.alpha)
        combined = adaptive.copy()
        combined[:, 1] |= 1 - p <= crc.q
        strategies = {
            "GBDT": (raw(test), None),
            "Platt": (p, None),
            "Deep ensemble": (ensemble(test), None),
            "Split": (p, split(scores_cal, p)),
            "Weighted Mondrian": (p, weighted),
            "Adaptive + fair": (p, combined),
        }
        volume = len(test) // 10
        capital = volume * 1200
        reserve = crc.budget * MAX_LOSS * len(test)
        limit = reserve + volume * 5500
        for method, (predicted, sets) in strategies.items():
            if sets is None:
                sets = nominal(predicted)
            if method == "Adaptive + fair":
                book = select(
                    predicted,
                    lgd,
                    ead,
                    margin,
                    sets,
                    g,
                    capital,
                    limit,
                    epsilon=0.04,
                    volume=volume,
                    reserve=reserve,
                    ambiguous_limit=0.4,
                )
                approved = book.approved
            else:
                eligible = np.flatnonzero(
                    sets[:, 0] & (~sets[:, 1] | (predicted < 0.4))
                )
                approved = np.zeros(len(test), bool)
                approved[eligible[np.argsort(predicted[eligible])[:volume]]] = True
            yield dict(
                dataset=name,
                batch=batch,
                method=method,
                total=len(frame),
                n=len(test),
                train_amount=amount.iloc[train].mean(),
                test_amount=amount.iloc[idx].mean(),
                train_default=frame.default.iloc[train].mean(),
                test_default=y.mean(),
                **metrics(test, predicted, sets, approved, capital),
            )
        aci.update(1 - adaptive[np.arange(len(y)), y].mean())
        crc.update(p, y, ead * lgd / MAX_LOSS)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        save(
            "uci",
            pd.DataFrame(
                row for name in ["taiwan", "german"] for row in evaluate(name)
            ),
        )
