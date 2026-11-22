"""Merton (1974) model with a rising carbon drain.

Equations (2), (3) and (4) of the scoping note, plus a 'jump' variant
where the market expects an abrupt regulatory shock instead of a slow drain.
"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize_scalar, brentq

from src import config as cfg


def drain_from_emissions(ci, price, rho):
    """Equation (2): delta = Pc * E * (1 - rho) / V.
    ci is carbon intensity in tCO2 per EUR m of assets, so E/V = ci / 1e6."""
    return ci * price * (1 - rho) / 1e6


def avg_drain(delta0, T, g=cfg.G):
    """Average drain over [0, T] when delta(t) = delta0 * exp(g t)."""
    T = np.asarray(T, dtype=float)
    if g == 0:
        return delta0 * np.ones_like(T)
    return delta0 * (np.exp(g * T) - 1) / (g * T)


def distance_to_default(T, lev=cfg.LEV0, sigma=cfg.SIGMA, r=cfg.R_FREE,
                        delta0=0.0, g=cfg.G):
    """Equation (3) under Q (drift = r)."""
    T = np.asarray(T, dtype=float)
    dbar = avg_drain(delta0, T, g)
    return (np.log(lev) + (r - dbar - 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))


def spread_bp(T, lev=cfg.LEV0, sigma=cfg.SIGMA, r=cfg.R_FREE, R=cfg.RECOVERY,
              delta0=0.0, g=cfg.G, jump=0.0, window=cfg.JUMP_WINDOW):
    """Equation (4) in basis points.

    jump > 0 adds a default intensity that only lives during the first
    `window` years (regulatory shock scenario). With jump = 0 this is
    exactly the scoping note model."""
    T = np.asarray(T, dtype=float)
    pd_merton = norm.cdf(-distance_to_default(T, lev, sigma, r, delta0, g))
    survival = (1 - pd_merton) * np.exp(-jump * np.minimum(T, window))
    pd_total = 1 - survival
    return -np.log(1 - (1 - R) * pd_total) / T * 1e4


def calibrate_delta0(target_bp, tenors=cfg.TENORS):
    """Find the delta0 that best matches a target curve (least squares)."""
    target_bp = np.asarray(target_bp)

    def loss(d):
        return np.sum((spread_bp(tenors, delta0=d) - target_bp) ** 2)

    res = minimize_scalar(loss, bounds=(0, 0.05), method="bounded")
    return res.x


def calibrate_jump(delta_high=cfg.DELTA_HIGH, delta_low=cfg.DELTA_LOW):
    """Find the jump intensity per unit of drain (kappa) such that the jump
    scenario gives the same 5y gap as the drift scenario.
    Then jump intensity = kappa * delta0."""
    gap_drift = spread_bp(5, delta0=delta_high) - spread_bp(5, delta0=delta_low)

    def f(kappa):
        hi = spread_bp(5, jump=kappa * delta_high)
        lo = spread_bp(5, jump=kappa * delta_low)
        return (hi - lo) - gap_drift

    return brentq(f, 1e-4, 50)


def term_structure(delta0, scenario="drift", kappa=None, tenors=cfg.TENORS, **kw):
    """Spread curve for one firm under the 'drift' or 'jump' scenario."""
    if scenario == "drift":
        return spread_bp(tenors, delta0=delta0, **kw)
    if kappa is None:
        kappa = calibrate_jump()
    return spread_bp(tenors, jump=kappa * delta0, **kw)


def slope_level_effects(delta_low, delta_high, scenario="drift", kappa=None):
    """Relative effect of carbon on the 5y level and on the 5-10y slope."""
    lo = term_structure(delta_low, scenario, kappa, tenors=[5, 10])
    hi = term_structure(delta_high, scenario, kappa, tenors=[5, 10])
    level_lo, level_hi = lo[0], hi[0]
    slope_lo, slope_hi = lo[1] - lo[0], hi[1] - hi[0]
    return {
        "level_low": level_lo, "level_high": level_hi,
        "slope_low": slope_lo, "slope_high": slope_hi,
        "level_effect": level_hi / level_lo - 1,
        "slope_effect": slope_hi / slope_lo - 1,
    }


def rho_sensitivity(rhos, ci_low=None, ci_high=None, price=cfg.P0):
    """Slope and level effects when the pass-through rate changes.
    By default the two firms are the ones of Table 1 (with rho = 0.4)."""
    if ci_low is None:
        ci_low = cfg.DELTA_LOW * 1e6 / (price * (1 - cfg.RHO))
        ci_high = cfg.DELTA_HIGH * 1e6 / (price * (1 - cfg.RHO))
    rows = []
    for rho in rhos:
        d_lo = drain_from_emissions(ci_low, price, rho)
        d_hi = drain_from_emissions(ci_high, price, rho)
        eff = slope_level_effects(d_lo, d_hi)
        rows.append({"rho": rho, "level_effect": eff["level_effect"],
                     "slope_effect": eff["slope_effect"]})
    return rows
