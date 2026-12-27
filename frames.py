"""
Coordinate Frame Conventions

KSP / kRPC's CelestialBody.reference_frame is the same frame with y and z exchanged (y to the north pole, z to 90 E),
which makes it left-handed.  The exchange below is the only place raw KSP vectors are converted.

Vessel axes, as kRPC's Vessel.reference_frame defines them:
x = right, y = forward (the nose), z = down (out of the "belly").
The control inputs follow KSP: pitch +1 moves the nose toward -z, yaw +1 toward+x, roll +1 rolls right.
"""

import math

import numpy as np

from .mathutil import unit, reject, clamp


def from_ksp(v):
    """Raw kRPC body-frame vector -> internal planet frame."""
    return np.array([v[0], v[2], v[1]], dtype=float)


def to_ksp(v):
    """Internal planet frame -> raw kRPC body-frame tuple."""
    return (float(v[0]), float(v[2]), float(v[1]))


def body_axes_from_ksp_quaternion(q):
    """(right, forward, down) unit vectors of the vessel in the INTERNAL frame,
    from kRPC's Vessel.rotation(body.reference_frame) quaternion (x, y, z, w).

    v_frame = q (x) v_vessel (x) q^-1, so the vessel axes are the columns of
    the rotation matrix of q; the y/z exchange then brings them into the
    internal frame.
    """
    x, y, z, w = q
    right = (1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w))
    forward = (2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w))
    down = (2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y))
    return from_ksp(right), from_ksp(forward), from_ksp(down)


def ksp_vector_to_vessel(q, v):
    """Raw frame vector -> raw vessel-axis components (q^-1 (x) v (x) q).

    Used for the angular velocity, which stays in KSP's left-handed convention
    from the stream to the attitude controller (see gnc/attitude.py).
    """
    x, y, z, w = q
    rows = ((1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)),
            (2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)),
            (2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)))
    return np.array([r[0] * v[0] + r[1] * v[1] + r[2] * v[2] for r in rows], dtype=float)


# ---------------------------------------------------------------------------
# Geodesy on a spherical body
# ---------------------------------------------------------------------------

def latlon(r):
    """(latitude, longitude) in radians of a planet-frame position."""
    return math.asin(clamp(r[2] / np.linalg.norm(r), -1.0, 1.0)), math.atan2(r[1], r[0])


def from_latlon(lat, lon, radius):
    c = math.cos(lat)
    return radius * np.array([c * math.cos(lon), c * math.sin(lon), math.sin(lat)])


def enu(r):
    """Local (east, north, up) unit vectors at position r."""
    up = unit(r)
    east = np.cross([0.0, 0.0, 1.0], up)
    if np.linalg.norm(east) < 1e-9:              # at a pole: pick any horizontal
        east = np.array([0.0, 1.0, 0.0])
    east = unit(east)
    return east, np.cross(up, east), up


def heading_vector(r, azimuth):
    """Horizontal unit vector at r pointing along a compass azimuth (rad, 0 = north, pi/2 = east)."""
    east, north, _ = enu(r)
    return math.cos(azimuth) * north + math.sin(azimuth) * east


def ground_distance(r_a, r_b, radius):
    """Great-circle distance between the ground tracks of two positions."""
    a = unit(r_a)
    b = unit(r_b)
    return radius * math.atan2(float(np.linalg.norm(np.cross(a, b))), float(np.dot(a, b)))


def roll_angle(right, forward, down, r):
    """Roll (rad) of the vessel about its nose relative to the local horizon:
    0 with the vessel's back toward the zenith, positive rolling right.
    Undefined (returns 0) when the nose is within ~1 deg of vertical."""
    up = unit(r)
    zen = reject(up, forward)
    if np.linalg.norm(zen) < 0.02:
        return 0.0
    zen = unit(zen)
    return math.atan2(-float(np.dot(zen, right)), -float(np.dot(zen, down)))
