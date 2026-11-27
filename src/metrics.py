import numpy as np

from .config import BIG_MOVE_BPS


def mae(y, pred):
    return float(np.mean(np.abs(np.asarray(y, dtype=float) - np.asarray(pred, dtype=float))))


def rmse(y, pred):
    return float(np.sqrt(np.mean((np.asarray(y, dtype=float) - np.asarray(pred, dtype=float)) ** 2)))


def direction_accuracy(y, pred):
    return float((np.sign(np.asarray(y)) == np.sign(np.asarray(pred))).mean() * 100)


def big_move_direction(y, pred, threshold=BIG_MOVE_BPS):
    y, pred = np.asarray(y), np.asarray(pred)
    mask = np.abs(y) > threshold
    return direction_accuracy(y[mask], pred[mask])


def improvement(base, value):
    return (base - value) / base * 100
