from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.special import logit
from threadpoolctl import threadpool_limits
from src.data import simulate, FEATURES
from src.conformal import (
    ACI,
    OnlineCRC,
    crc_threshold,
    split,
    scores,
    weighted_mondrian,
)
from src.optimization import rwa, disparity, select, odds_gaps
from src.conformal.delayed import replay

CAPITAL = 114000
LIMIT = 1280000
VOLUME = 300
MAX_LOSS = 8250
EPSILONS = [0.005, 0.02, 0.04, 0.08, 0.16, 0.3]
OUT = Path("reports")


def ece(p, y):
    bins = np.minimum((10 * p).astype(int), 9)
    return np.abs(np.bincount(bins, weights=y - p)).sum() / len(y)


def fit(train, validation, features=FEATURES, epochs=150):
    x, y = train[features], train.default
    tree = HistGradientBoostingClassifier(
        max_iter=100, max_leaf_nodes=15, random_state=1
    ).fit(x, y)

    def raw(frame):
        return tree.predict_proba(frame[features])[:, 1]

    def logits(frame):
        return logit(raw(frame).clip(1e-6, 1 - 1e-6))[:, None]

    platt = LogisticRegression().fit(logits(validation), validation.default)

    def calibrated(frame):
        return platt.predict_proba(logits(frame))[:, 1]

    models = [
        make_pipeline(
            StandardScaler(),
            MLPClassifier((32, 16, 8), tol=0.001, random_state=i, max_iter=epochs),
        ).fit(x, y)
        for i in range(5)
    ]

    def ensemble(frame):
        return np.mean([m.predict_proba(frame[features])[:, 1] for m in models], axis=0)

    return raw, calibrated, ensemble


def nominal(p):
    return np.column_stack([p < 0.9, p > 0.1])


def metrics(frame, p, sets, x, capital_limit=CAPITAL):
    y, g, ead, lgd, margin = [
        frame[k].to_numpy() for k in ["default", "group", "ead", "lgd", "margin"]
    ]
    hit = sets[np.arange(len(y)), y]
    capital = 0.08 * rwa(p, lgd, ead) @ x
    loss = (ead * lgd * y) @ x
    return dict(
        coverage=hit.mean(),
        worst_group=min(hit[g == i].mean() for i in [0, 1]),
        ece=ece(p, y),
        gap=disparity(x, g),
        approved=x.sum(),
        capital=capital,
        shortfall=max(0, capital - capital_limit),
        realized_loss=loss,
        raroc=((ead * margin) @ x - loss) / capital if capital else np.nan,
        expected_loss=(ead * lgd * p) @ x,
        empty=(~sets.any(axis=1)).mean(),
        ambiguous=sets.all(axis=1).mean(),
        missed=(ead * lgd * y * ~sets[:, 1]).mean() / MAX_LOSS,
    )


def run_seed(seed, sweep=False):
    stream = simulate(seed=seed)
    train, validation, cal = [
        pd.concat([next(stream) for _ in range(k)]) for k in [7, 2, 3]
    ]
    raw, platt, ensemble = fit(train, validation)
    cp = platt(cal)
    cy = cal.default.to_numpy()
    calibration = scores(cp, cy)
    controllers = [
        ACI(target=a, alpha=a) for a in ([0.05, 0.1, 0.15] if sweep else [0.1])
    ]
    crc = OnlineCRC(
        crc_threshold(cp, cy, (cal.ead * cal.lgd).to_numpy() / MAX_LOSS, 0.035)
    )
    initial_q = crc.q
    history = []
    records, front, loans = [], [], []
    for frame in stream:
        m = int(frame.month.iloc[0])
        if sweep:
            print("Month", m, flush=True)
        y, g, ead, lgd, margin = [
            frame[k].to_numpy() for k in ["default", "group", "ead", "lgd", "margin"]
        ]
        p = platt(frame)
        history.append((p, y, ead * lgd / MAX_LOSS))
        weighted = weighted_mondrian(
            calibration,
            cal.group.to_numpy(),
            p,
            g,
            cal[FEATURES].to_numpy(),
            frame[FEATURES].to_numpy(),
        )
        strategies = {
            "GBDT": (raw(frame), None),
            "Platt": (p, None),
            "Deep ensemble": (ensemble(frame), None),
            "Split": (p, split(calibration, p)),
            "Weighted Mondrian": (p, weighted),
        }
        common = dict(
            seed=seed,
            month=m,
            default_rate=y.mean(),
            gdp=frame.gdp.iloc[0],
            rate=frame.rate.iloc[0],
            unemployment=frame.unemployment.iloc[0],
        )
        for name, (pd_hat, sets) in strategies.items():
            if sets is None:
                sets = nominal(pd_hat)
            x = np.zeros(len(y), bool)
            eligible = np.flatnonzero(sets[:, 0] & (~sets[:, 1] | (pd_hat < 0.15)))
            rank = np.argsort((margin - pd_hat * lgd)[eligible])
            x[eligible[rank[-VOLUME:]]] = True
            records.append(
                dict(**common, method=name, **metrics(frame, pd_hat, sets, x))
            )
        for aci in controllers:
            adaptive = split(calibration, p, aci.alpha)
            combined = adaptive.copy()
            combined[:, 1] |= 1 - p <= crc.q
            for fairness in (
                ["demographic_parity", "equalized_odds"]
                if sweep
                else ["demographic_parity"]
            ):
                for eps in EPSILONS if sweep else [0.04]:
                    book = select(
                        p,
                        lgd,
                        ead,
                        margin,
                        combined,
                        g,
                        CAPITAL,
                        LIMIT,
                        eps,
                        VOLUME,
                        crc.budget * MAX_LOSS * len(y),
                        fairness=fairness,
                        absolute_gap=100 if fairness == "equalized_odds" else 0.0,
                    )
                    tpr, fpr = odds_gaps(book.approved, g, p)
                    result = dict(
                        fairness=fairness,
                        tpr_gap=tpr,
                        fpr_gap=fpr,
                        **common,
                        target=round(1 - aci.target, 2),
                        epsilon=eps,
                        forecast=book.raroc,
                        bound=book.bound,
                        **metrics(frame, p, combined, book.approved),
                    )
                    front.append(result)
                    if (
                        fairness == "demographic_parity"
                        and eps == 0.04
                        and aci.target == 0.1
                    ):
                        review = ~combined.any(axis=1) | (
                            combined.all(axis=1) & (p >= 0.15)
                        )
                        loans.append(
                            pd.DataFrame(
                                dict(
                                    month=m,
                                    loan=np.arange(len(y)) + 1,
                                    group=g,
                                    pd=p,
                                    ead=ead,
                                    lgd=lgd,
                                    capital=0.08 * rwa(p, lgd, ead),
                                    margin=margin,
                                    labels=np.array(["empty", "0", "1", "0 or 1"])[
                                        combined[:, 0] + 2 * combined[:, 1]
                                    ],
                                    decision=np.select(
                                        [review, book.approved],
                                        ["Review", "Approve"],
                                        default="Decline",
                                    ),
                                    outcome=y,
                                )
                            )
                        )
                        records.append(
                            dict(
                                **result,
                                method="Adaptive + fair",
                                alpha=aci.alpha,
                                q=crc.q,
                                review=review.mean(),
                            )
                        )
            aci.update(1 - adaptive[np.arange(len(y)), y].mean())
        records[-1]["crc_loss"] = crc.update(p, y, ead * lgd / MAX_LOSS)

    return (
        pd.DataFrame(records),
        pd.DataFrame(front),
        pd.concat(loans),
        pd.DataFrame(replay(history, calibration, initial_q, seed)),
    )


def save(name, frame):
    frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")


def run():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Audit seed 42 across both fairness constraints",
    )
    args = parser.parse_args()
    if args.sweep:
        monthly, sweep, loans, _ = run_seed(42, True)
        save("monthly", monthly)
        save("sweep", sweep)
        save("loans", loans)
        return
    results = []
    delays = []
    for seed in range(42, 62):
        print("Seed", seed, flush=True)
        rows, _, _, feedback = run_seed(seed)
        results.append(rows)
        delays.append(feedback)
    save("replications", pd.concat(results))
    save("feedback", pd.concat(delays))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
