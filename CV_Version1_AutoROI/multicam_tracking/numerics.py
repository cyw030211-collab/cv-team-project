"""Independent NumPy implementation of mapped uncertainty and conservative fusion."""

import numpy as np


def positive(matrix, floor=1e-6):
    matrix = np.asarray(matrix, float)
    if matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError("Invalid covariance")
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    return (vectors * np.maximum(values, floor)) @ vectors.T


def mapped_covariance(H, pixel, pixel_std, calibration_std):
    H = np.asarray(H, float)
    homogeneous = H @ [*pixel, 1.0]
    if not np.isfinite(homogeneous).all() or abs(homogeneous[2]) < 1e-8:
        raise ValueError("Point at projective horizon")
    xy = homogeneous[:2] / homogeneous[2]
    J = (H[:2, :2] - np.outer(xy, H[2, :2])) / homogeneous[2]
    R = J @ np.diag(np.asarray(pixel_std) ** 2) @ J.T
    return xy, positive(R + np.eye(2) * calibration_std**2)


def mahalanobis(delta, covariance):
    delta = np.asarray(delta, float)
    return float(delta @ np.linalg.solve(positive(covariance), delta))


def cosine(a, b):
    if a is None or b is None:
        return None
    a, b = np.asarray(a), np.asarray(b)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(1 - np.clip(a @ b / denominator, -1, 1)) if denominator > 1e-10 else None


def intersection(measurements):
    """Covariance intersection does not assume cross-camera errors independent."""
    xy, R = measurements[0]
    xy, R = np.array(xy, float), positive(R)
    for next_xy, next_R in measurements[1:]:
        a, b = np.linalg.inv(R), np.linalg.inv(positive(next_R))
        choices = []
        for weight in np.linspace(0, 1, 21):
            cov = np.linalg.inv(weight * a + (1 - weight) * b)
            mean = cov @ (weight * a @ xy + (1 - weight) * b @ next_xy)
            choices.append((np.linalg.slogdet(cov)[1], mean, cov))
        _, xy, R = min(choices, key=lambda item: item[0])
    return xy, R


class MotionFilter:
    def __init__(self, xy, R, time_s, accel_std=2.0):
        self.x = np.r_[xy, 0.0, 0.0]
        self.P = np.zeros((4, 4))
        self.P[:2, :2] = R
        self.P[2:, 2:] = np.eye(2) * 9
        self.time_s = time_s
        self.accel_std = accel_std

    def predict(self, time_s):
        dt = time_s - self.time_s
        if dt < -1e-8:
            raise ValueError("Time must be monotonic")
        F = np.eye(4)
        F[:2, 2:] = np.eye(2) * dt
        G = np.vstack((np.eye(2) * dt**2 / 2, np.eye(2) * dt))
        self.x = F @ self.x
        self.P = positive(F @ self.P @ F.T + G @ G.T * self.accel_std**2)
        self.time_s = time_s

    def update(self, xy, R):
        R = positive(R)
        S = self.P[:2, :2] + R
        K = np.linalg.solve(S, self.P[:2, :]).T
        self.x += K @ (xy - self.x[:2])
        A = np.eye(4)
        A[:, :2] -= K
        self.P = positive(A @ self.P @ A.T + K @ R @ K.T)
