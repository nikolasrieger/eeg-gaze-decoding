import numpy as np


def med(y, pred):
    """Mean Euclidean distance (px) over rows where the target is finite."""
    y, pred = np.asarray(y), np.asarray(pred)
    m = np.isfinite(y).all(1)
    return float(np.linalg.norm(y[m] - pred[m], axis=1).mean())
