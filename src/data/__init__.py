"""Public cross sections and reproducible synthetic vintages."""

from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.special import expit

ARCHIVES = {
    "german": "144/statlog+german+credit+data.zip",
    "taiwan": "350/default+of+credit+card+clients.zip",
}


def public(name):
    with urlopen(
        "https://archive.ics.uci.edu/static/public/" + ARCHIVES[name], timeout=60
    ) as response:
        archive = ZipFile(BytesIO(response.read()))
    with archive:
        if name == "german":
            frame = pd.read_csv(archive.open("german.data"), sep=r"\s+", header=None)
            frame.columns = [f"A{i}" for i in range(1, 22)]
            frame["default"] = frame.pop("A21") - 1
        else:
            frame = pd.read_excel(
                BytesIO(archive.read("default of credit card clients.xls")), header=1
            ).drop(columns="ID")
            frame.rename(columns={frame.columns[-1]: "default"}, inplace=True)
    if not set(frame.default.unique()) == {0, 1}:
        raise ValueError("Unexpected UCI labels")
    return frame


FEATURES = ["income", "debt", "utilization", "arrears"]


def simulate(n=1100, seed=42):
    rng = np.random.default_rng(seed)
    for month in range(-11, 49):
        shock = 1.0 if 12 <= month <= 17 else 1.45 if 33 <= month <= 40 else 0.0
        cycle = np.sin(month / 5) * 0.18 if month > 0 else 0.0
        gdp = 2 + cycle - 4 * shock
        rate = 3 - cycle + 2 * shock
        unemployment = 5 - cycle + 3 * shock
        group = rng.binomial(1, 0.43, n)
        income = rng.normal(0, 1, n) - 0.52 * group + 0.08 * (gdp - 2)
        debt = rng.normal(0, 1, n) + 0.45 * group + 0.16 * (rate - 3)
        utilization = expit(0.6 * debt + rng.normal(size=n))
        arrears = rng.poisson(np.exp(-1.6 + 0.3 * debt - 0.2 * income))
        log_odds = (
            -3.35
            - 0.55 * income
            + 0.62 * debt
            + 1.2 * (utilization - 0.5)
            + 0.65 * arrears
            + 0.31 * (unemployment - 5)
            + 0.15 * shock * debt
        )
        yield pd.DataFrame(
            dict(
                month=month,
                gdp=gdp,
                rate=rate,
                unemployment=unemployment,
                group=group,
                income=income,
                debt=debt,
                utilization=utilization,
                arrears=arrears,
                ead=rng.uniform(5000, 15000, n),
                lgd=rng.uniform(0.25, 0.55, n),
                margin=rng.uniform(0.025, 0.075, n),
                default=rng.binomial(1, expit(log_odds)),
            )
        )


if __name__ == "__main__":
    for name in ARCHIVES:
        frame = public(name)
        print(name, frame.shape, frame.default.mean())
