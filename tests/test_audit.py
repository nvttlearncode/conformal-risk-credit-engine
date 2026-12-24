import numpy as np
import pandas as pd
from src.experiment import CAPITAL, LIMIT, VOLUME, OUT, MAX_LOSS
from src.optimization import disparity, rwa
from src.report import aggregate


def test_all_policies_and_months():
    monthly = pd.read_csv(OUT / "monthly.csv")
    assert monthly.groupby("method").month.nunique().tolist() == [48] * 6
    sweep = pd.read_csv(OUT / "sweep.csv")
    assert len(sweep) == 48 * 36
    dp = sweep[sweep.fairness == "demographic_parity"]
    eo = sweep[sweep.fairness == "equalized_odds"]
    assert len(dp) == len(eo) == 864
    assert (dp.gap <= dp.epsilon + 1e-8).all()
    assert (eo[["tpr_gap", "fpr_gap"]].max(axis=1) <= eo.epsilon + 1e-8).all()
    assert (sweep.capital <= CAPITAL + 1e-4).all()
    assert (sweep.bound <= LIMIT + 1e-4).all()
    assert (sweep.approved == VOLUME).all()
    for _, rows in aggregate(sweep).groupby(["fairness", "target"]):
        assert rows[rows.efficient].raroc.is_monotonic_increasing


def test_reconcile_every_vintage():
    loans = pd.read_csv(OUT / "loans.csv", dtype={"labels": str})
    monthly = pd.read_csv(OUT / "monthly.csv")
    adaptive = monthly[monthly.alpha.notna()].set_index("month")
    assert len(loans) == 52800
    for m, frame in loans.groupby("month"):
        row = adaptive.loc[m]
        np.testing.assert_array_equal(frame.loan, np.arange(1, 1101))
        selected = frame.decision.eq("Approve").to_numpy()
        assert selected.sum() == VOLUME
        assert np.isclose(disparity(selected, frame.group.to_numpy()), row.gap)
        assert np.isclose(
            (0.08 * rwa(frame.pd, frame.lgd, frame.ead))[selected].sum(), row.capital
        )
        loss = frame.ead * frame.lgd
        assert np.isclose((loss * frame.outcome)[selected].sum(), row.realized_loss)
        worst = loss[frame.labels.str.contains("1") & selected].sum()
        assert np.isclose(worst + 0.035 * MAX_LOSS * len(frame), row.bound)
        hit = frame.labels.str.contains("1") & frame.outcome.eq(
            1
        ) | frame.labels.str.contains("0") & frame.outcome.eq(0)
        assert np.isclose(hit.mean(), row.coverage)
        review = frame.labels.eq("empty") | (
            frame.labels.eq("0 or 1") & frame.pd.ge(0.15)
        )
        assert frame.decision.eq("Review").equals(review)
