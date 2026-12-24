import numpy as np
import pytest
from src.conformal import (
    scores,
    threshold,
    split,
    mondrian,
    weighted,
    density_ratio,
    weighted_mondrian,
    ACI,
    OnlineCRC,
    crc_threshold,
)


def test_exact_rank_bound():
    # Exhaust every possible test rank conditional on unordered scores.
    for n in range(1, 55):
        values = np.linspace(0, 1, n + 1)
        hits = sum(
            v <= threshold(np.delete(values, i), 0.1) for i, v in enumerate(values)
        )
        assert hits == np.ceil(0.9 * (n + 1))


def test_exchangeable_repeated():
    rng = np.random.default_rng(129)
    hits = []
    for _ in range(3000):
        p = rng.random(100)
        y = rng.binomial(1, p)
        hits.append(split(scores(p[:-1], y[:-1]), p[-1:])[0, y[-1]])
    assert 0.88 < np.mean(hits) < 0.92


def test_mondrian_sparse_and_absent():
    cal = np.repeat([0.2, 0.8], 20)
    groups = np.repeat([0, 1], 20)
    target = np.arange(3)
    result = mondrian(cal, groups, np.full(3, 0.3), target)
    assert result.tolist() == [[False, False], [True, True], [True, True]]
    assert split(cal[:3], np.array([0.3])).all()


def test_weighted():
    cal = np.linspace(0.01, 0.4, 49)
    p = np.array([0.15, 0.43, 0.9])
    np.testing.assert_array_equal(
        weighted(cal, p, np.ones(49), np.ones(3)), split(cal, p)
    )
    assert weighted(cal, p, np.ones(49), np.full(3, 100.0)).all()
    with pytest.raises(ValueError):
        weighted(cal, p, np.zeros(49), np.ones(3))


def test_shift_direction_and_unseen_group():
    x = np.arange(50)[:, None]
    a, b = density_ratio(x, x + 10)
    assert a[0] < 1 < b[-1]
    assert weighted_mondrian(
        x.ravel() / 100, np.zeros(50), np.ones(50) * 0.2, np.ones(50), x, x
    ).all()


def test_aci_abrupt_drift():
    rng = np.random.default_rng(4)
    controller = ACI()
    cal = rng.uniform(size=199)
    errors = []
    for i in range(3000):
        error = float(
            rng.beta(8 if i >= 1000 else 1, 1) > threshold(cal, controller.alpha)
        )
        errors.append(error)
        controller.update(error)
    assert abs(np.mean(errors[1000:]) - 0.1) < 0.003
    assert controller.alpha < 0.05


def test_crc_correction_and_online_bound():
    p = np.linspace(0.05, 0.95, 100)
    y = np.ones(100)
    severity = np.ones(100) * 0.5
    q = crc_threshold(p, y, severity, 0.05)
    assert ((1 - p > q).sum() * 0.5 + 1) / 101 <= 0.05
    assert crc_threshold(p[:3], y[:3], severity[:3], 0.05) == 1.0
    controller = OnlineCRC(q)
    losses = [controller.update(p, y * (i > 200), severity) for i in range(2000)]
    assert np.mean(losses) <= controller.budget + (1 + controller.gamma) / (
        2000 * controller.gamma
    )
