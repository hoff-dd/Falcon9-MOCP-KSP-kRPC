"""
Mission Definition
"""

import dataclasses
import json
import math
from dataclasses import dataclass, field
from typing import List

import numpy as np

from . import frames
from .atmosphere import G0


@dataclass
class Body:
    """Defaults are Real Solar System's Earth as KSP models it (a sphere)."""
    name: str = 'Earth'
    mu: float = 3.98600446148608e14
    radius: float = 6371000.0
    rotation_rate: float = 7.292115333257243e-05

    @property
    def spin(self):
        return np.array([0.0, 0.0, self.rotation_rate])


@dataclass
class Limits:
    max_q: float = 30000.0                 # Pa, ascent
    max_q_alpha: float = 1500.0            # Pa*rad, ascent (q times angle of attack)
    max_accel_g: float = 4.5               # thrust acceleration limit, both stages
    fairing_altitude: float = 105000.0     # m, jettison above this
    # Stage-1 return
    max_q_descent: float = 65000.0         # Pa
    # Integral of sqrt(rho) * v^3.15 over the descent (SI).  The entry burn exists
    # to keep this down; the value reproduces the limit the vehicle has been flown to.
    max_entry_heat: float = 1.94e10
    max_landing_accel: float = 45.0        # m/s^2 thrust acceleration, landing burn


@dataclass
class Mission:
    body: Body = field(default_factory=Body)
    # Planet-frame position of the vehicle's centre of mass on the pad.
    launch_site: List[float] = field(default_factory=lambda: [916207.9793012807, -5518993.266540391,
                                                              3048219.368707657])
    # Target orbit
    apoapsis_alt: float = 200e3
    periapsis_alt: float = 200e3
    inclination_deg: float = 35.0
    southerly: bool = False                # launch toward the south-east instead of north-east
    # 'orbit': both stages to orbit.  'rtls': stage 1 returns to the landing site.
    mode: str = 'orbit'
    # After separation in 'rtls' mode KSP can only fly one of the two vehicles:
    # 'booster' follows stage 1 to the landing, 'upper' follows stage 2 to orbit.
    follow: str = 'booster'
    # Planet-frame position of the booster's centre of mass when standing on the
    # landing site (default: the landing zone the vehicle has been landing on).
    landing_site: List[float] = field(default_factory=lambda: [920730.8905711139, -5522898.357692815,
                                                               3039723.9433398247])
    limits: Limits = field(default_factory=Limits)
    vertical_rise_time: float = 8.0        # s straight up before the pitch programme
    staging_coast_time: float = 8.0        # s from MECO to stage-2 thrust
    booster_flip_time: float = 11.0        # s from MECO to boostback thrust

    # -- derived ------------------------------------------------------------
    @property
    def r_site(self):
        return np.array(self.launch_site, dtype=float)

    @property
    def r_landing(self):
        return np.array(self.landing_site, dtype=float)

    @property
    def inclination(self):
        return math.radians(self.inclination_deg)

    @property
    def site_latitude(self):
        return frames.latlon(self.r_site)[0]

    def orbit_targets(self):
        """Insertion happens at periapsis.  Returns a dict of the inertial
        conditions there: radius, speed, |h| and h_z."""
        mu = self.body.mu
        r_p = self.body.radius + self.periapsis_alt
        r_a = self.body.radius + self.apoapsis_alt
        a = 0.5 * (r_a + r_p)
        v_p = math.sqrt(mu * (2.0 / r_p - 1.0 / a))
        h = r_p * v_p
        return {'radius': r_p, 'speed': v_p, 'h': h, 'h_z': h * math.cos(self.inclination),
                'sma': a, 'energy': -mu / (2.0 * a)}

    def launch_azimuth(self):
        """Inertial launch azimuth (rad from north, clockwise) for the target
        inclination; due east when the inclination equals the site latitude."""
        s = math.cos(self.inclination) / math.cos(self.site_latitude)
        az = math.asin(max(-1.0, min(1.0, s)))
        return math.pi - az if self.southerly else az

    def check(self):
        problems = []
        if self.apoapsis_alt < self.periapsis_alt:
            problems.append('apoapsis is below periapsis')
        if self.periapsis_alt < 120e3:
            problems.append('periapsis below 120 km is inside the atmosphere')
        lat = abs(math.degrees(self.site_latitude))
        if not (lat - 1e-6 <= self.inclination_deg <= 180.0 - lat + 1e-6):
            problems.append('inclination %.2f deg is not reachable from latitude %.2f deg'
                            % (self.inclination_deg, lat))
        if self.mode not in ('orbit', 'rtls'):
            problems.append('unknown mode ' + repr(self.mode))
        if self.follow not in ('booster', 'upper'):
            problems.append('unknown follow option ' + repr(self.follow))
        if problems:
            raise ValueError('; '.join(problems))
        return self

    # -- persistence --------------------------------------------------------
    def to_dict(self):
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        if isinstance(d.get('body'), dict):
            d['body'] = Body(**d['body'])
        if isinstance(d.get('limits'), dict):
            known = {f.name for f in dataclasses.fields(Limits)}
            d['limits'] = Limits(**{k: v for k, v in d['limits'].items() if k in known})
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def save(self, path):
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))


# ---------------------------------------------------------------------------
# Orbit from a planet-frame state
# ---------------------------------------------------------------------------

def inertial_velocity(body, r, v):
    """Planet-frame velocity -> velocity in the non-rotating frame that
    instantaneously coincides with the planet frame."""
    return np.asarray(v, dtype=float) + np.cross(body.spin, r)


def orbit_elements(body, r, v):
    """Apsis altitudes, inclination and friends from a planet-frame state."""
    r = np.asarray(r, dtype=float)
    vi = inertial_velocity(body, r, v)
    rn = float(np.linalg.norm(r))
    energy = 0.5 * float(vi @ vi) - body.mu / rn
    h = np.cross(r, vi)
    hn = float(np.linalg.norm(h))
    ecc = math.sqrt(max(0.0, 1.0 + 2.0 * energy * hn * hn / body.mu ** 2))
    if energy < 0.0:
        sma = -body.mu / (2.0 * energy)
        apo = sma * (1.0 + ecc) - body.radius
    else:
        sma = float('inf')
        apo = float('inf')
    p = hn * hn / body.mu
    peri = p / (1.0 + ecc) - body.radius
    return {'apoapsis_alt': apo, 'periapsis_alt': peri, 'sma': sma, 'eccentricity': ecc,
            'inclination_deg': math.degrees(math.acos(max(-1.0, min(1.0, h[2] / hn)))),
            'energy': energy, 'h': hn, 'speed': float(np.linalg.norm(vi)),
            'flight_path_angle_deg': math.degrees(math.asin(max(-1.0, min(1.0, float(r @ vi) / (rn * np.linalg.norm(vi) + 1e-9)))))}


def surface_gravity(body):
    return body.mu / body.radius ** 2


__all__ = ['Body', 'Limits', 'Mission', 'inertial_velocity', 'orbit_elements', 'surface_gravity', 'G0']
