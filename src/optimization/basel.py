import numpy as np
from scipy.special import ndtr, ndtri


def rwa(pd, lgd, ead):
    p = np.clip(pd, 0.0005, 1 - 1e-9)
    rho = 0.03 + 0.13 * (np.exp(-35 * p) - np.exp(-35)) / (1 - np.exp(-35))
    stressed = ndtr((ndtri(p) + np.sqrt(rho) * ndtri(0.999)) / np.sqrt(1 - rho))
    return 12.5 * ead * np.maximum(lgd, 0.3) * (stressed - p)
