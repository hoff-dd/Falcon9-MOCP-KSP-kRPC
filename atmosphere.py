"""
Atmosphere Model

`standard_atmosphere(h)` is the US Standard Atmosphere 1976, which Real Solar System's Earth follows closely.

`AtmosphereFit` Smooth polynomial fits of ln(density), ln(pressure) and the speed of sound against altitude, built
either from the standard atmosphere or from samples probed from the running game.
"""

import math

import numpy as np

G0 = 9.80665
R_AIR = 287.05287
GAMMA_AIR = 1.4
P0_STD = 101325.0

# geopotential base heights (m), lapse rates (K/m), base temperatures and pressures
_LAYERS = [
    (0.0, -0.0065, 288.15, 101325.0),
    (11000.0, 0.0, 216.65, 22632.06),
    (20000.0, 0.001, 216.65, 5474.889),
    (32000.0, 0.0028, 228.65, 868.0187),
    (47000.0, 0.0, 270.65, 110.9063),
    (51000.0, -0.0028, 270.65, 66.93887),
    (71000.0, -0.002, 214.65, 3.956420),
]
_H_TOP = 84852.0 # geopotential height where the layer table ends
_R_EARTH_STD = 6356766.0

# Above 86 km: tabulated 1976 values (geometric altitude m, density kg/m^3, pressure Pa)
_UPPER = [
    (86000.0, 6.958e-6, 0.3734),
    (90000.0, 3.416e-6, 0.1836),
    (100000.0, 5.604e-7, 3.201e-2),
    (110000.0, 9.708e-8, 7.104e-3),
    (120000.0, 2.222e-8, 2.538e-3),
    (150000.0, 2.076e-9, 4.542e-4),
    (200000.0, 2.541e-10, 8.474e-5),
    (300000.0, 1.916e-11, 8.770e-6),
    (500000.0, 5.215e-13, 3.024e-7),
]


def standard_atmosphere(h):
    """(density kg/m^3, pressure Pa, speed of sound m/s) at geometric altitude h (m)."""
    h = max(float(h), -2000.0)
    if h >= _UPPER[0][0]:
        if h >= _UPPER[-1][0]:
            return 0.0, 0.0, 274.0
        for (h0, d0, p0), (h1, d1, p1) in zip(_UPPER, _UPPER[1:]):
            if h <= h1:
                w = (h - h0) / (h1 - h0)
                return (math.exp(math.log(d0) + w * (math.log(d1) - math.log(d0))),
                        math.exp(math.log(p0) + w * (math.log(p1) - math.log(p0))), 274.0)
    z = _R_EARTH_STD * h / (_R_EARTH_STD + h) # geopotential height
    z = min(z, _H_TOP)
    base = _LAYERS[0]
    for layer in _LAYERS:
        if z >= layer[0]:
            base = layer
    zb, lapse, tb, pb = base
    if lapse == 0.0:
        t = tb
        p = pb * math.exp(-G0 * (z - zb) / (R_AIR * tb))
    else:
        t = tb + lapse * (z - zb)
        p = pb * (t / tb) ** (-G0 / (lapse * R_AIR))
    return p / (R_AIR * t), p, math.sqrt(GAMMA_AIR * R_AIR * t)


class AtmosphereFit:
    """Smooth altitude fits: ln(rho), ln(p) and speed of sound as polynomials in
    x = h / h_ref over [0, h_fit]; above h_fit the density and pressure keep
    decaying exponentially with the scale height they have there."""

    DEGREE = 8
    H_FIT = 105000.0
    H_REF = 100000.0

    def __init__(self, rho_coef, p_coef, a_coef, p_sea_level, top_scale_height):
        self.rho_coef = [float(c) for c in rho_coef]
        self.p_coef = [float(c) for c in p_coef]
        self.a_coef = [float(c) for c in a_coef]
        self.p_sea_level = float(p_sea_level)
        self.top_scale_height = float(top_scale_height)

    # -- construction -------------------------------------------------------
    @classmethod
    def from_samples(cls, altitudes, densities, pressures, sound_speeds=None):
        """Fit from samples. They should span 0 to ~100 km (thin above 80 km is fine)."""
        h = np.asarray(altitudes, dtype=float)
        rho = np.asarray(densities, dtype=float)
        p = np.asarray(pressures, dtype=float)
        ok = (rho > 0.0) & (p > 0.0) & (h <= cls.H_FIT + 1.0)
        if ok.sum() < cls.DEGREE + 3:
            raise ValueError('not enough atmosphere samples to fit')
        x = h[ok] / cls.H_REF
        rho_coef = np.polyfit(x, np.log(rho[ok]), cls.DEGREE)
        p_coef = np.polyfit(x, np.log(p[ok]), cls.DEGREE)
        if sound_speeds is None:
            sound_speeds = [standard_atmosphere(a)[2] for a in h]
        a = np.asarray(sound_speeds, dtype=float)
        a_ok = ok & (h <= 90000.0)
        a_coef = np.polyfit(h[a_ok] / cls.H_REF, a[a_ok], cls.DEGREE)
        # scale height at the top of the fit, from the fitted slope there
        slope = np.polyval(np.polyder(rho_coef), cls.H_FIT / cls.H_REF) / cls.H_REF
        top_scale_height = float(np.clip(-1.0 / slope, 4000.0, 12000.0)) if slope < 0 else 6000.0
        p_sl = float(np.exp(np.polyval(p_coef, 0.0)))
        return cls(rho_coef, p_coef, a_coef, p_sl, top_scale_height)

    @classmethod
    def standard(cls):
        hs = np.concatenate([np.arange(0.0, 30000.0, 500.0), np.arange(30000.0, cls.H_FIT + 1.0, 1000.0)])
        rows = [standard_atmosphere(h) for h in hs]
        return cls.from_samples(hs, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows])

    def to_dict(self):
        return {'rho_coef': self.rho_coef, 'p_coef': self.p_coef, 'a_coef': self.a_coef,
                'p_sea_level': self.p_sea_level, 'top_scale_height': self.top_scale_height}

    @classmethod
    def from_dict(cls, d):
        return cls(d['rho_coef'], d['p_coef'], d['a_coef'], d['p_sea_level'], d['top_scale_height'])

    @staticmethod
    def _poly(coef, x):
        y = 0.0
        for c in coef:
            y = y * x + c
        return y

    def density(self, h):
        hc = min(max(h, 0.0), self.H_FIT)
        return math.exp(self._poly(self.rho_coef, hc / self.H_REF) - max(h - self.H_FIT, 0.0) / self.top_scale_height)

    def pressure(self, h):
        hc = min(max(h, 0.0), self.H_FIT)
        return math.exp(self._poly(self.p_coef, hc / self.H_REF) - max(h - self.H_FIT, 0.0) / self.top_scale_height)

    def sound_speed(self, h):
        return self._poly(self.a_coef, min(max(h, 0.0), 90000.0) / self.H_REF)

    def density_sx(self, h):
        import casadi
        hc = casadi.fmin(casadi.fmax(h, 0.0), self.H_FIT)
        return casadi.exp(self._poly(self.rho_coef, hc / self.H_REF)
                          - casadi.fmax(h - self.H_FIT, 0.0) / self.top_scale_height)

    def pressure_sx(self, h):
        import casadi
        hc = casadi.fmin(casadi.fmax(h, 0.0), self.H_FIT)
        return casadi.exp(self._poly(self.p_coef, hc / self.H_REF)
                          - casadi.fmax(h - self.H_FIT, 0.0) / self.top_scale_height)

    def sound_speed_sx(self, h):
        import casadi
        return self._poly(self.a_coef, casadi.fmin(casadi.fmax(h, 0.0), 90000.0) / self.H_REF)
