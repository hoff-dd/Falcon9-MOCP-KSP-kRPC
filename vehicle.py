"""
Rocket Definition

Yhe defaults below describe the Falcon9-Python craft of the KSP install this project was
developed against (PEKKAsMods Falcon 9 with the Realism Overhaul configs).

Engine model (RealFuels):  mass flow = f * mdot_max,  thrust = mass flow * g0 * Isp(p),
with f the mass-flow fraction (0, or min_throttle..1) and Isp linear in ambient
pressure between the vacuum and sea-level values.
"""

import dataclasses
import json
from dataclasses import dataclass, field
from typing import List

from .atmosphere import G0, P0_STD
from .mathutil import interp1


@dataclass
class EngineSpec:
    thrust_vac: float                 # N, one engine at full throttle in vacuum
    isp_vac: float                    # s
    isp_sl: float                     # s at one standard atmosphere
    min_throttle: float = 0.40        # lowest mass-flow fraction the engine runs at
    # Seconds from the throttle-up command of a cold engine to thrust, as an
    # impulse-equivalent dead time (measured on Merlin relights: ~2.4 s of nothing,
    # then a ~0.9 s ramp).
    spool_time: float = 2.85
    response_time: float = 0.19       # s, first-order thrust response once running

    @property
    def mdot_max(self):
        return self.thrust_vac / (self.isp_vac * G0)

    def exhaust_velocity(self, pressure):
        x = pressure / P0_STD
        return G0 * (self.isp_vac + (self.isp_sl - self.isp_vac) * x)

    def thrust(self, fraction, pressure, count=1):
        return count * fraction * self.mdot_max * self.exhaust_velocity(pressure)

    def ksp_throttle(self, fraction):
        """KSP throttle-axis value that delivers mass-flow fraction `fraction`.
        RealFuels maps the axis onto min..max, and an axis value of exactly 0
        shuts the engine down (costing an ignition to restart)."""
        if fraction <= 0.0:
            return 0.0
        x = (fraction - self.min_throttle) / max(1.0 - self.min_throttle, 1e-6)
        return min(max(x, 0.005), 1.0)

    def fraction_from_ksp(self, axis):
        return 0.0 if axis <= 0.0 else self.min_throttle + (1.0 - self.min_throttle) * axis


@dataclass
class BoosterSpec:
    """Stage-1 recovery configuration."""
    boostback_engines: int = 3
    entry_engines: int = 3
    landing_engines: int = 1
    # Action groups of the craft: toggling `ag_to_three` shuts down six engines
    # (9 -> 3), toggling `ag_to_one` two more (3 -> 1).  Grid fins are on Brakes,
    # landing legs on Gear.
    ag_to_three: int = 5
    ag_to_one: int = 6
    # Drag area (m^2) against Mach number flying engines-first with the fins out,
    # measured in the glides of 2026-09-23..27 (FAR axial force / q).
    cda_mach: List[float] = field(default_factory=lambda: [0.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 4.0])
    cda_value: List[float] = field(default_factory=lambda: [8.6, 8.6, 8.9, 9.1, 9.35, 10.97, 10.36, 9.79, 9.57, 9.57])
    cda_ballistic: float = 5.3        # m^2, fins stowed (coast up to and over apogee)
    landing_reserve: float = 800.0    # kg of propellant the plan keeps at touchdown
    # Height of the centre of mass above the ground with the legs resting on it.
    com_height: float = 20.05
    legs_contact_height: float = 0.66  # legs first touch this far above the rest height

    def cda(self, mach):
        return interp1(mach, self.cda_mach, self.cda_value)


@dataclass
class Vehicle:
    name: str = 'Falcon 9 (defaults)'
    liftoff_mass: float = 570945.5        # kg leaving the pad (launch clamps excluded)
    upper_mass: float = 120854.2          # kg above the separation plane at liftoff
    s1_propellant: float = 430600.0       # kg usable in stage 1 at liftoff
    s2_propellant: float = 108500.0       # kg usable in stage 2
    fairing_mass: float = 2600.0          # kg jettisoned with the fairing
    s1_engine: EngineSpec = field(default_factory=lambda: EngineSpec(922740.0, 317.08, 295.67))
    s1_engine_count: int = 9
    s2_engine: EngineSpec = field(default_factory=lambda: EngineSpec(1045860.0, 351.48, 141.58))
    cda_ascent: float = 5.3               # m^2, full stack nose-first
    booster: BoosterSpec = field(default_factory=BoosterSpec)
    ag_liftoff: int = 4                   # cosmetic (vent effect); 0 = none
    source: str = 'defaults'              # 'defaults', 'probed', or a file name

    # -- derived ------------------------------------------------------------
    @property
    def s1_inert_mass(self):
        """Stage 1 with its usable propellant gone."""
        return self.liftoff_mass - self.upper_mass - self.s1_propellant

    @property
    def s2_burnout_mass(self):
        """Stage 2 inert mass plus payload (fairing gone)."""
        return self.upper_mass - self.fairing_mass - self.s2_propellant

    def check(self):
        """Raise ValueError if the numbers cannot describe a rocket."""
        problems = []
        if not self.liftoff_mass > self.upper_mass > 0:
            problems.append('liftoff mass must exceed the upper-stack mass')
        if self.s1_inert_mass < 0.02 * self.s1_propellant:
            problems.append('stage-1 inert mass %.0f kg is implausibly small' % self.s1_inert_mass)
        if self.s2_burnout_mass <= 0:
            problems.append('stage-2 burnout mass is not positive')
        twr = self.s1_engine.thrust(1.0, P0_STD, self.s1_engine_count) / (self.liftoff_mass * G0)
        if twr < 1.05:
            problems.append('liftoff thrust-to-weight %.2f is too low' % twr)
        if problems:
            raise ValueError('; '.join(problems))
        return self

    def to_dict(self):
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        for key in ('s1_engine', 's2_engine'):
            if isinstance(d.get(key), dict):
                d[key] = EngineSpec(**d[key])
        if isinstance(d.get('booster'), dict):
            d['booster'] = BoosterSpec(**d['booster'])
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def save(self, path):
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            v = cls.from_dict(json.load(f))
        v.source = path
        return v
