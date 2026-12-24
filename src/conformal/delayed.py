"""Prequential cohort feedback. No future labels enter predict()."""

from dataclasses import dataclass
import numpy as np
from .adaptive import ACI, OnlineCRC
from .split import split


@dataclass
class Vintage:
    sets: np.ndarray
    missed_weight: np.ndarray
    error: float = 0.0
    loss: float = 0.0
    credited: bool = False

    def revision(self, signal):
        # Soft outcomes allow unbiased inversion of the delinquency channel.
        miss0, miss1 = (~self.sets).T
        error = np.clip(np.mean((1 - signal) * miss0 + signal * miss1), 0, 1)
        loss = np.clip(np.mean(signal * self.missed_weight), 0, 1)
        delta = (error - self.error, loss - self.loss)
        self.error, self.loss = error, loss
        return delta


class Delayed:
    def __init__(self, calibration, q, delay, proxy):
        if delay not in (1, 3, 6):
            raise ValueError("Expected 1, 3 or 6 months")
        self.calibration = calibration
        self.delay = delay
        self.proxy = proxy
        self.aci = ACI()
        self.crc = OnlineCRC(q)
        self.pending = {}

    def predict(self, month, p, severity):
        sets = split(self.calibration, p, self.aci.alpha)
        missing = 1 - p > self.crc.q
        self.pending[month] = Vintage(sets, severity * missing)
        combined = sets.copy()
        combined[:, 1] |= ~missing
        return combined

    def observe(self, month, origin, signal):
        age = month - origin
        if age == self.delay:
            vintage = self.pending.pop(origin)
        elif self.proxy and age in (1, 2) and age < self.delay:
            vintage = self.pending[origin]
            sensitivity, false_positive = CHANNEL[age]
            signal = (signal.astype(float) - false_positive) / (
                sensitivity - false_positive
            )
        else:
            raise ValueError("Signal outside observation window")
        error, loss = vintage.revision(signal)
        # Subtract each vintage's target once, then book only revisions.
        if not vintage.credited:
            error -= self.aci.target
            loss -= self.crc.budget
            vintage.credited = True
        self.aci.alpha -= self.aci.gamma * error
        self.crc.q = max(0.0, self.crc.q + self.crc.gamma * loss)


# P(DPD | eventual default), P(DPD | repayment), nested 60 in 30.
CHANNEL = {1: (0.78, 0.09), 2: (0.63, 0.025)}


def delinquency(y, rng):
    u = rng.random(len(y))
    return {age: u < np.where(y, tpr, fpr) for age, (tpr, fpr) in CHANNEL.items()}


def replay(stream, calibration, q, seed):
    rng = np.random.default_rng([seed, 301])
    controllers = [
        Delayed(calibration, q, d, proxy) for d in (1, 3, 6) for proxy in (False, True)
    ]
    history = {}
    for month, (p, y, severity) in enumerate(stream, 1):
        for controller in controllers:
            for origin in list(controller.pending):
                age = month - origin
                if age == controller.delay:
                    controller.observe(month, origin, history[origin][0])
                elif controller.proxy and age in CHANNEL:
                    controller.observe(month, origin, history[origin][1][age])
            sets = controller.predict(month, p, severity)
            yield dict(
                seed=seed,
                month=month,
                delay=controller.delay,
                proxy=controller.proxy,
                alpha=controller.aci.alpha,
                q=controller.crc.q,
                pending=len(controller.pending),
                coverage=sets[np.arange(len(y)), y].mean(),
                ambiguous=sets.all(axis=1).mean(),
                missed=(severity * y * ~sets[:, 1]).mean(),
            )
        history[month] = (y, delinquency(y, rng))
        history.pop(month - 6, None)
