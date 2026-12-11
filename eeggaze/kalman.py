import numpy as np

from .data import segments


def state_space(dt=.25, lag=4, q=1000.):
    n, I = lag + 2, np.eye(2)
    F = np.zeros((2 * n, 2 * n))
    slot = lambda i: slice(2 * i, 2 * i + 2)
    F[slot(0), slot(0)], F[slot(0), slot(1)], F[slot(1), slot(1)] = I, dt * I, I
    F[slot(2), slot(0)] = I                      # lag 1 <- current position
    for j in range(3, n):
        F[slot(j), slot(j - 1)] = I              # lag j-1 <- lag j-2
    G = np.vstack([dt * dt / 2 * I, dt * I])
    Q = np.zeros((2 * n, 2 * n))
    Q[:4, :4] = q * G @ G.T
    H = np.zeros((2, 2 * n))
    H[:, slot(0)], H[:, slot(n - 1)] = I, -I
    return F, Q, H


def kalman_filter(z, R=.1, q=1000., dt=.25, lag=4, p0=(400., 300.), position_var=1e4, velocity_var=1e5):
    """Filter predicted changes z [n, 2] of consecutive windows -> filtered changes [n, 2]. R: scalar or 2x2."""
    R = R * np.eye(2) if np.isscalar(R) else np.asarray(R, float)
    F, Q, H = state_space(dt, lag, q)
    x = np.zeros(len(F))
    x[:2] = p0
    P = np.diag(np.r_[[position_var] * 2, [velocity_var] * 2, np.zeros(len(F) - 4)])
    for _ in range(lag):                         # create the lagged slots before the first measurement
        x, P = F @ x, F @ P @ F.T + Q
    out = np.empty((len(z), 2))
    for k, zk in enumerate(np.asarray(z, float)):
        if k:
            x, P = F @ x, F @ P @ F.T + Q
        S = H @ P @ H.T + R
        K = np.linalg.solve(S, H @ P).T
        x = x + K @ (zk - H @ x)
        A = np.eye(len(F)) - K @ H
        P = A @ P @ A.T + K @ R @ K.T
        out[k] = H @ x
    return out


def filter_stream(pred, time, **kw):
    """Filter every contiguous segment of a window stream independently."""
    out = np.empty_like(pred)
    for s in segments(time):
        out[s] = kalman_filter(pred[s], **kw)
    return out
