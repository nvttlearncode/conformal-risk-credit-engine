from itertools import combinations
import numpy as np
import pandas as pd
import pytest
from src.optimization import select, rwa, disparity
from src.experiment import metrics, ece
from src.data import simulate, public


def test_irb():
    assert rwa(0.01, 0.45, 10000) == pytest.approx(4570, rel=0.02)
    assert rwa(0, 0.2, 100) == rwa(0.0005, 0.3, 100)
    assert rwa(0.08, 0.45, 200) == 2 * rwa(0.08, 0.45, 100)


def test_solver_against_enumeration():
    p = np.array([0.01, 0.06, 0.04, 0.03, 0.02, 0.07])
    g = np.repeat([0, 1], 3)
    sets = np.column_stack([np.ones(6, bool), np.array([1, 0, 0, 1, 0, 0], bool)])
    ead = np.array([1200, 900, 1400, 1100, 1300, 1600])
    lgd = np.full(6, 0.45)
    margin = np.array([0.1, 0.055, 0.08, 0.1, 0.05, 0.09])
    args = p, lgd, ead, margin, sets, g
    book = select(*args, capital=130, loss_limit=600, epsilon=0, volume=2, reserve=50)
    feasible = []
    for pair in combinations(range(6), 2):
        x = np.isin(np.arange(6), pair)
        cost = 0.08 * rwa(p, lgd, ead) @ x
        if (
            disparity(x, g) == 0
            and cost <= 130
            and (ead * lgd * sets[:, 1]) @ x + 50 <= 600
        ):
            feasible.append((ead * (margin - lgd * p)) @ x / cost)
    assert book.raroc == pytest.approx(max(feasible))
    assert book.bound <= 600 and disparity(book.approved, g) == 0
    assert not select(*args, 1, 600, volume=2).approved.any()
    assert not select(*args, 130, 49, volume=2, reserve=50).approved.any()


def test_metric_identity():
    frame = next(simulate(50))
    p = frame.default.to_numpy().astype(float)
    assert ece(p, p) == 0
    result = metrics(frame, p, np.eye(2, dtype=bool)[p.astype(int)], np.ones(50, bool))
    assert result["coverage"] == result["worst_group"] == 1
    assert result["realized_loss"] == result["expected_loss"]


def test_stream():
    series = list(simulate())
    assert len(series) == 60
    assert sum(len(f) for f in series[12:]) == 52800
    assert sum(f.gdp.iloc[0] < 0 for f in series) == 14
    pd.testing.assert_frame_equal(series[0], next(simulate()))


@pytest.mark.network
@pytest.mark.parametrize("name,n,bad", [("german", 1000, 300), ("taiwan", 30000, 6636)])
def test_public(name, n, bad):
    frame = public(name)
    assert len(frame) == n and frame.default.sum() == bad
