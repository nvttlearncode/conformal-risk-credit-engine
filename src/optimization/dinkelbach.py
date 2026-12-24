import warnings
from dataclasses import dataclass
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from .basel import rwa
from .fairness import contrasts


def disparity(x, groups):
    return abs(x[groups == 0].mean() - x[groups == 1].mean())


@dataclass
class Book:
    approved: np.ndarray
    raroc: float
    bound: float


def select(
    pd,
    lgd,
    ead,
    margin,
    sets,
    groups,
    capital,
    loss_limit,
    epsilon=0.04,
    volume=300,
    reserve=0.0,
    ambiguous_limit=0.15,
    fairness="demographic_parity",
    absolute_gap=0.0,
):
    """Maximize predicted net income / minimum capital at fixed origination count."""
    if set(np.unique(groups)) != {0, 1} or volume < 1:
        raise ValueError("Need two groups and positive volume")
    cost = 0.08 * rwa(pd, lgd, ead)
    profit = ead * (margin - pd * lgd)
    worst = ead * lgd * sets[:, 1]
    eligible = sets[:, 0] & (~sets[:, 1] | (pd < ambiguous_limit))
    rates = contrasts(groups, pd, fairness)
    rows = np.vstack([np.ones(len(pd)), cost, worst, rates])
    constraints = LinearConstraint(
        rows,
        [volume, -np.inf, -np.inf, *([-epsilon] * len(rates))],
        [volume, capital, loss_limit - reserve, *([epsilon] * len(rates))],
    )
    ratio = 1.3
    for _ in range(40):
        # HiGHS supports absolute MIP gaps via SciPy's passthrough options.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Unrecognized options detected.*mip_abs_gap"
            )
            result = milp(
                ratio * cost - profit,
                integrality=1,
                bounds=Bounds(0, eligible.astype(float)),
                constraints=constraints,
                options={"mip_rel_gap": 1e-4, "mip_abs_gap": absolute_gap or 1e-6},
            )
        if result.status == 2:
            return Book(np.zeros(len(pd), bool), np.nan, 0.0)
        if not result.success:
            raise RuntimeError(result.message)
        x = result.x > 0.5
        if (
            x.sum() != volume
            or cost @ x > capital + 1e-5
            or worst @ x + reserve > loss_limit + 1e-5
            or np.max(np.abs(rates @ x)) > epsilon + 1e-8
            or np.any(x & ~eligible)
        ):
            raise ArithmeticError("Rounded solution violated a constraint")
        updated = (profit @ x) / (cost @ x)
        if abs(updated - ratio) < 1e-6 or (
            absolute_gap and abs(updated - ratio) * (cost @ x) <= absolute_gap
        ):
            return Book(x, updated, worst @ x + reserve)
        ratio = updated
    raise RuntimeError("Fractional objective failed to converge")
