from dataclasses import dataclass
import numpy as np


@dataclass
class ACI:
    target: float = 0.1
    gamma: float = 0.35
    alpha: float = 0.1

    def update(self, error):
        self.alpha += self.gamma * (self.target - error)


def crc_threshold(p, y, severity, budget):
    """Smallest default inclusion threshold meeting corrected calibration risk."""
    if not 0 < budget < 1 or np.any((severity < 0) | (severity > 1)):
        raise ValueError("Expected normalized loss and interior budget")
    order = np.argsort(1 - p)
    loss = (severity * y)[order]
    residual = np.r_[loss.sum(), loss.sum() - np.cumsum(loss)]
    valid = np.flatnonzero((residual + 1) / (len(p) + 1) <= budget)
    if not len(valid):
        return 1.0
    return np.r_[0, 1 - p[order]][valid[0]]


@dataclass
class OnlineCRC:
    """Integral online update for bounded, missed default loss."""

    q: float
    budget: float = 0.035
    gamma: float = 3.0

    def update(self, p, y, severity):
        loss = np.mean(severity * y * ((1 - p) > self.q))
        self.q = max(0.0, self.q + self.gamma * (loss - self.budget))
        return loss
