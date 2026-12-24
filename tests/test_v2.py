import numpy as np
import pandas as pd
import pytest
from scipy.stats import t
from src.conformal.delayed import Delayed, delinquency, replay
from src.data import simulate
from src.experiment import OUT
from src.optimization import select, odds_gaps
from src.statistics import intervals, recovery


def test_equalized_odds_binds_both_soft_strata():
    group = np.repeat([0, 1], 3)
    p = np.tile([0.01, 0.1, 0.3], 2)
    args = (
        p,
        np.full(6, 0.4),
        np.full(6, 1000.0),
        np.array([0.2, 0.01, 0.01, 0.01, 0.5, 0.01]),
        np.tile([True, False], (6, 1)),
        group,
        500,
        1000,
    )
    dp = select(*args, volume=2, epsilon=0)
    eo = select(*args, volume=2, epsilon=0, fairness="equalized_odds")
    assert min(odds_gaps(dp.approved, group, p)) > 0
    assert eo.approved.sum() == 2
    for weight in (p, 1 - p):
        rates = [
            np.average(eo.approved[group == i], weights=weight[group == i])
            for i in [0, 1]
        ]
        assert np.isclose(*rates)
    assert eo.raroc < dp.raroc
    with pytest.raises(ValueError):
        select(*args, volume=2, fairness="other")


def test_proxy_revisions_credit_one_budget():
    y = np.array([1, 1, 0, 1])
    params = (np.linspace(0, 0.4, 100), 0.5, 3)
    base, proxy = [Delayed(*params, enabled) for enabled in [False, True]]
    for c in [base, proxy]:
        c.predict(1, np.full(4, 0.1), np.full(4, 0.4))
    with pytest.raises(ValueError):
        base.observe(2, 1, y)
    proxy.observe(2, 1, np.array([1, 0, 1, 1]))
    assert proxy.aci.alpha < base.aci.alpha and proxy.crc.q > base.crc.q
    proxy.observe(3, 1, np.array([1, 0, 0, 0]))
    for c in [base, proxy]:
        c.observe(4, 1, y)
        assert not c.pending
    assert proxy.aci.alpha == pytest.approx(base.aci.alpha)
    assert proxy.crc.q == pytest.approx(base.crc.q)


def test_censoring_and_no_lookahead():
    def path(label):
        stream = [(np.full(100, 0.1), np.full(100, label), np.full(100, 0.5))] * 8
        return pd.DataFrame(replay(stream, np.linspace(0, 0.4, 100), 0.4, 42))

    a, b = path(0), path(1)
    mask = (a.delay == 6) & ~a.proxy
    assert a[mask].pending.tolist() == [1, 2, 3, 4, 5, 6, 6, 6]
    np.testing.assert_allclose(
        a.loc[mask, ["alpha", "q"]][:6], b.loc[mask, ["alpha", "q"]][:6]
    )
    assert a[mask].alpha.iloc[6] != b[mask].alpha.iloc[6]
    signals = delinquency(np.arange(200) % 2, np.random.default_rng(42))
    assert np.all(signals[2] <= signals[1])


def test_reproducible_paths():
    def generate(seed):
        stream = [
            (np.full(len(f), 0.2), f.default.to_numpy(), f.lgd.to_numpy())
            for f in simulate(n=40, seed=seed)
        ]
        return pd.DataFrame(replay(stream, np.linspace(0, 0.5, 99), 0.55, seed))

    first = generate(42)
    pd.testing.assert_frame_equal(first, generate(42))
    assert not first.coverage.equals(generate(43).coverage)


def test_intervals_use_seed_not_month():
    data = pd.DataFrame(
        dict(method="A", seed=[1, 1, 2, 2, 3, 3], value=[0, 0, 1, 1, 2, 2])
    )
    mean, half = intervals(data, ["method"], ["value"])
    assert mean.iloc[0, 0] == 1
    assert half.iloc[0, 0] == pytest.approx(t.ppf(0.975, 2) / np.sqrt(3))


def test_replications_and_recovery():
    rep = pd.read_csv(OUT / "replications.csv")
    assert set(rep.seed) == set(range(42, 62))
    assert len(rep) == 20 * 48 * 6
    assert not rep.duplicated(["seed", "month", "method"]).any()
    delayed = pd.read_csv(OUT / "feedback.csv")
    immediate = delayed[(delayed.delay == 1) & ~delayed.proxy]
    reference = rep[rep.method == "Adaptive + fair"]
    np.testing.assert_allclose(immediate.coverage, reference.coverage)
    gains = recovery(delayed)
    assert len(gains) == 240
    assert (
        gains[gains.censored].wait == np.where(gains[gains.censored].onset == 12, 6, 8)
    ).all()


def test_real_and_dashboard():
    data = pd.read_csv(OUT / "uci.csv")
    assert (
        data.groupby(["dataset", "method"]).n.sum().tolist() == [300] * 6 + [9000] * 6
    )
    adaptive = data[data.method == "Adaptive + fair"]
    assert (adaptive.gap <= 0.04).all() and (adaptive.approved > 0).all()
    html = OUT / "index.html"
    assert html.stat().st_size < 400000
    assert "https://cdn.plot.ly/" in html.read_text()
