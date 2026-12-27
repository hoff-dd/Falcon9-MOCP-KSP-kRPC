import bisect
import math

import numpy as np


def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def norm(v):
    return float(np.linalg.norm(v))


def unit(v, fallback=None):
    n = np.linalg.norm(v)
    if n > 1e-12:
        return np.asarray(v, dtype=float) / n
    if fallback is None:
        raise ValueError('cannot normalise a zero vector')
    return np.asarray(fallback, dtype=float)


def reject(v, axis):
    """Component of v perpendicular to the unit vector axis."""
    return v - np.dot(v, axis) * axis


def angle_between(a, b):
    """Angle (rad) between two vectors, safe for parallel inputs."""
    a = unit(a)
    b = unit(b)
    return math.atan2(norm(np.cross(a, b)), float(np.dot(a, b)))


def limit_norm(v, max_norm):
    n = np.linalg.norm(v)
    return v if n <= max_norm else v * (max_norm / n)


def rotate_toward(a, b, max_angle):
    """Unit vector a turned toward unit vector b by at most max_angle (rad)."""
    ang = angle_between(a, b)
    if ang <= max_angle or ang < 1e-9:
        return unit(b)
    axis = np.cross(a, b)
    n = np.linalg.norm(axis)
    if n < 1e-9:                      # antiparallel: any perpendicular axis will do
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        n = np.linalg.norm(axis)
    return rotate_about(a, axis / n, max_angle)


def rotate_about(v, axis, angle):
    """Rodrigues rotation of v about the unit vector axis (right-handed)."""
    c, s = math.cos(angle), math.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * np.dot(axis, v) * (1.0 - c)


def interp1(x, xs, ys):
    """Linear interpolation of one scalar on ascending lists, clamped at the ends."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect.bisect_right(xs, x)
    x0, x1 = xs[i - 1], xs[i]
    return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - x0) / (x1 - x0)


def wrap_deg(a):
    """Angle wrapped into (-180, 180]."""
    return (a + 180.0) % 360.0 - 180.0


class LowPass:
    """First-order low-pass with a time constant, tolerant of uneven sampling."""

    def __init__(self, tau, value=None):
        self.tau = float(tau)
        self.value = value

    def update(self, x, dt):
        if self.value is None:
            self.value = x
        else:
            k = 1.0 - math.exp(-max(dt, 0.0) / self.tau)
            self.value = self.value + k * (x - self.value)
        return self.value
