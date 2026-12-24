"""Other retail IRB proxies and binary Dinkelbach iterations."""

from dataclasses import dataclass
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.optimize import milp, Bounds, LinearConstraint


def rwa(pd, lgd, ead):
    p = np.clip(pd, 0.0005, 1 - 1e-9)
    rho = 0.03 + 0.13 * (np.exp(-35 * p) - np.exp(-35)) / (1 - np.exp(-35))
    stressed = ndtr((ndtri(p) + np.sqrt(rho) * ndtri(0.999)) / np.sqrt(1 - rho))
    return 12.5 * ead * np.maximum(lgd, 0.3) * (stressed - p)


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
):
    """Maximize predicted net income / minimum capital at fixed origination count."""
    if set(np.unique(groups)) != {0, 1} or volume < 1:
        raise ValueError("Need two groups and positive volume")
    cost = 0.08 * rwa(pd, lgd, ead)
    profit = ead * (margin - pd * lgd)
    worst = ead * lgd * sets[:, 1]
    eligible = sets[:, 0] & (~sets[:, 1] | (pd < ambiguous_limit))
    # Fixed volume makes the parity constraint an integer interval for group 0.
    n0, n1 = np.bincount(groups)
    scale = n0 * n1 / (n0 + n1)
    lower = np.ceil((volume / n1 - epsilon) * scale - 1e-10)
    upper = np.floor((volume / n1 + epsilon) * scale + 1e-10)
    if lower > upper:
        return Book(np.zeros(len(pd), bool), np.nan, 0.0)
    rows = np.array([np.ones(len(pd)), cost, worst, groups == 0])
    constraints = LinearConstraint(
        rows,
        [volume, -np.inf, -np.inf, lower],
        [volume, capital, loss_limit - reserve, upper],
    )
    ratio = 1.3
    for _ in range(40):
        result = milp(
            ratio * cost - profit,
            integrality=1,
            bounds=Bounds(0, eligible.astype(float)),
            constraints=constraints,
            options={"mip_rel_gap": 1e-4},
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
            or disparity(x, groups) > epsilon + 1e-8
            or np.any(x & ~eligible)
        ):
            raise ArithmeticError("Rounded solution violated a constraint")
        updated = (profit @ x) / (cost @ x)
        if abs(updated - ratio) < 1e-6:
            return Book(x, updated, worst @ x + reserve)
        ratio = updated
    raise RuntimeError("Fractional objective failed to converge")
