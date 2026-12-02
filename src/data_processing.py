"""Data: simulate a CDS panel, or load the Refinitiv files, then build the
cross-section and the panel of monthly changes used in analysis.py.

Every data source ends up in the same 3 tables:
  firms : issuer_id, sector, carbon_intensity, leverage, log_size, asset_vol, rating_num
  cds   : date, issuer_id, tenor, spread_bp, n_contrib
  eua   : date, eua, cycle   (cycle = observable gas / industrial cycle variable)
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from src import config as cfg
from src import model

# common 5y-10y term premium (bp) that the Merton model alone does not produce
TERM_PREMIUM = 15.0


# ---------------------------------------------------------------------------
# 1. Simulation
# ---------------------------------------------------------------------------

def simulate_eua(rng, start=cfg.START_DATE, end=cfg.END_DATE):
    """Monthly EUA price. Its log change has a predictable part driven by the
    cycle variable and an unpredictable part (the surprise)."""
    dates = pd.date_range(start, end, freq="ME")
    n = len(dates)
    cycle_shock = rng.normal(0, 1, n)              # observable (gas, industry)
    surprise = rng.normal(0, 1, n)                 # policy news
    # a few big policy months (2030 target, Fit for 55, ETS reform deal)
    for d, size in [("2020-09-30", 2.5), ("2021-07-31", 2.0), ("2022-12-31", 1.5)]:
        surprise[dates.get_loc(pd.Timestamp(d))] += size
    dlog = 0.015 + 0.04 * cycle_shock + 0.06 * surprise
    price = 25 * np.exp(np.cumsum(dlog))
    return pd.DataFrame({"date": dates, "eua": price, "cycle": cycle_shock,
                         "true_surprise": surprise})


def simulate_firms(n, rng):
    """Cross-section of issuers with sector, carbon intensity and financials."""
    names = list(cfg.SECTORS)
    shares = np.array([cfg.SECTORS[s]["share"] for s in names])
    sector = rng.choice(names, size=n, p=shares / shares.sum())
    base_ci = np.array([cfg.SECTORS[s]["ci"] for s in sector])
    rho = np.array([cfg.SECTORS[s]["rho"] for s in sector])
    ci = base_ci * np.exp(rng.normal(0, 0.5, n))

    # heavy industry is a bit more levered (a confounder the controls must handle)
    heavy = np.log1p(base_ci) / np.log1p(250)
    lev = np.exp(np.log(2.9) - 0.15 * heavy + rng.normal(0, 0.12, n))   # V/D
    vol = rng.uniform(0.20, 0.32, n)
    log_size = rng.normal(9, 1, n)                                     # log assets (EUR m)

    # rating built from the carbon-free 5y distance to default (agencies'
    # financial view). 1 = AAA ... 10 = B
    dd5 = model.distance_to_default(5, lev, vol)
    rating = np.clip(np.round(11 - 3 * dd5), 1, 10)

    return pd.DataFrame({
        "issuer_id": [f"F{i:03d}" for i in range(n)],
        "sector": sector, "carbon_intensity": ci, "rho": rho,
        "lev_ratio": lev, "leverage": 1 / lev, "asset_vol": vol,
        "log_size": log_size, "rating_num": rating,
    })


def simulate_panel(firms, eua, rng, scenario="drift", kappa=None, noise_10y=4.0):
    """Monthly CDS curves for every firm.

    The market at date t expects the carbon price to grow from P_t at rate G,
    so the initial drain is delta0_it = CI_i * P_t * (1 - rho_i) / 1e6.
    """
    if kappa is None:
        kappa = model.calibrate_jump()
    n, T = len(firms), len(eua)
    tenors = np.array(cfg.TENORS, dtype=float)

    # sector curve effects (level and slope) correlated with sector carbon
    sec_names = sorted(firms["sector"].unique())
    sec_level = {s: rng.normal(0, 8) + 0.03 * cfg.SECTORS[s]["ci"] for s in sec_names}
    sec_slope = {s: rng.normal(0, 3) + 0.02 * cfg.SECTORS[s]["ci"] for s in sec_names}

    # firm specific curve shape that the model does not explain
    firm_level = rng.normal(0, 10, n)
    firm_slope = rng.normal(0, 5, n)

    # time variation of leverage: random walk + exposure to the cycle.
    # heavy emitters are more cyclical: good cycle -> EUA up AND assets up.
    beta_cycle = 0.01 * firms["carbon_intensity"].values / 100
    cyc = eua["cycle"].values
    log_lev = (np.log(firms["lev_ratio"].values)[:, None]
               + np.cumsum(rng.normal(0, 0.01, (n, T)), axis=1)
               + np.cumsum(beta_cycle[:, None] * cyc[None, :], axis=1))

    # number of dealers on the 10y point (bigger firms are more liquid)
    mean_contrib = np.exp(0.4 * (firms["log_size"].values - 9) + 1.1)

    rows = []
    for j in range(T):
        price = eua["eua"].iloc[j]
        d0 = model.drain_from_emissions(firms["carbon_intensity"].values, price,
                                        firms["rho"].values)
        n_contrib = rng.poisson(mean_contrib)
        for i in range(n):
            lev_it = np.exp(log_lev[i, j])
            vol_i = firms["asset_vol"].iloc[i]
            if scenario == "drift":
                curve = model.spread_bp(tenors, lev=lev_it, sigma=vol_i, delta0=d0[i])
            else:
                curve = model.spread_bp(tenors, lev=lev_it, sigma=vol_i,
                                        jump=kappa * d0[i])
            sec = firms["sector"].iloc[i]
            # extra level and slope terms (slope grows linearly from 5y to 10y)
            w = np.clip((tenors - 5) / 5, 0, None)
            curve = (curve + sec_level[sec] + firm_level[i]
                     + w * (TERM_PREMIUM + sec_slope[sec] + firm_slope[i]))
            noise_sd = np.where(tenors == 10, noise_10y, 2.0)
            curve = curve + rng.normal(0, noise_sd)
            # illiquid 10y: provider extrapolates from 7y with a generic shape
            if n_contrib[i] < cfg.MIN_CONTRIB:
                curve[-1] = curve[-2] * 1.05
            curve = np.maximum(curve, 0.5)
            for k, t in enumerate(cfg.TENORS):
                rows.append((eua["date"].iloc[j], firms["issuer_id"].iloc[i], t,
                             curve[k], n_contrib[i] if t == 10 else 10))
    cds = pd.DataFrame(rows, columns=["date", "issuer_id", "tenor", "spread_bp", "n_contrib"])

    # time varying leverage is stored with the firms (average) and per month
    lev_panel = pd.DataFrame(1 / np.exp(log_lev), columns=eua["date"].values)
    lev_panel["issuer_id"] = firms["issuer_id"].values
    lev_panel = lev_panel.melt(id_vars="issuer_id", var_name="date", value_name="leverage_t")
    lev_panel["date"] = pd.to_datetime(lev_panel["date"])
    return cds, lev_panel


def simulate_cross_section(n, rng, scenario="drift", kappa=None, noise_10y=4.0,
                           firm_noise=5.0):
    """Fast one-date version used for the power analysis.
    Returns one row per firm with s5, s10 and slope."""
    if kappa is None:
        kappa = model.calibrate_jump()
    firms = simulate_firms(n, rng)
    d0 = model.drain_from_emissions(firms["carbon_intensity"].values, cfg.P0,
                                    firms["rho"].values)
    kw = dict(lev=firms["lev_ratio"].values, sigma=firms["asset_vol"].values)
    if scenario == "drift":
        s5 = model.spread_bp(5, delta0=d0, **kw)
        s10 = model.spread_bp(10, delta0=d0, **kw)
    else:
        s5 = model.spread_bp(5, jump=kappa * d0, **kw)
        s10 = model.spread_bp(10, jump=kappa * d0, **kw)
    s5 = s5 + rng.normal(0, 10, n)
    s10 = s10 + TERM_PREMIUM + rng.normal(0, 10, n) + rng.normal(0, firm_noise, n) + rng.normal(0, noise_10y, n)
    firms["s5"], firms["s10"] = s5, s10
    firms["slope"] = s10 - s5
    return firms


def make_simulated_data(scenario="drift", seed=cfg.SEED, save=True):
    """Simulate everything and save it to data/simulated/."""
    rng = np.random.default_rng(seed)
    eua = simulate_eua(rng)
    firms = simulate_firms(cfg.N_FIRMS, rng)
    cds, lev_panel = simulate_panel(firms, eua, rng, scenario=scenario)
    if save:
        out = cfg.SIM_DIR / scenario
        out.mkdir(parents=True, exist_ok=True)
        firms.to_csv(out / "firms.csv", index=False)
        cds.to_csv(out / "cds.csv", index=False)
        eua.to_csv(out / "eua.csv", index=False)
        lev_panel.to_csv(out / "leverage_monthly.csv", index=False)
    return firms, cds, eua, lev_panel


# ---------------------------------------------------------------------------
# 2. Real data (files written by refinitiv_loader.py)
# ---------------------------------------------------------------------------

def load_raw_data(raw_dir=cfg.RAW_DIR):
    """Read the csv files saved by refinitiv_loader.py."""
    for f in ["firms.csv", "cds.csv", "eua.csv"]:
        if not (raw_dir / f).exists():
            raise FileNotFoundError(f"{raw_dir / f} is missing. Run: python main.py "
                                    "--source real --download")
    firms = pd.read_csv(raw_dir / "firms.csv")
    cds = pd.read_csv(raw_dir / "cds.csv", parse_dates=["date"])
    eua = pd.read_csv(raw_dir / "eua.csv", parse_dates=["date"])
    if "cycle" not in eua.columns:
        eua["cycle"] = 0.0

    # daily -> monthly (last quote of the month). Liquidity proxy: number of
    # distinct daily quotes in the month. A 10y quote that never moves is most
    # likely filled by the provider, like the "< 3 dealers" case of the simulation.
    cds["date"] = cds["date"] + pd.offsets.MonthEnd(0)
    g = cds.sort_values("date").groupby(["issuer_id", "tenor", "date"])["spread_bp"]
    monthly = g.last().to_frame()
    if "n_contrib" in cds.columns:
        monthly["n_contrib"] = cds.groupby(["issuer_id", "tenor", "date"])["n_contrib"].last()
    else:
        monthly["n_contrib"] = g.nunique()
    cds = monthly.reset_index().dropna(subset=["spread_bp"])
    eua["date"] = eua["date"] + pd.offsets.MonthEnd(0)
    eua = eua.groupby("date").last().reset_index()
    lev_panel = None
    if (raw_dir / "leverage_monthly.csv").exists():
        lev_panel = pd.read_csv(raw_dir / "leverage_monthly.csv", parse_dates=["date"])
        lev_panel["date"] = lev_panel["date"] + pd.offsets.MonthEnd(0)
    # keep only firms that have CDS quotes
    firms = firms[firms["issuer_id"].isin(cds["issuer_id"].unique())]
    return firms, cds, eua, lev_panel


# ---------------------------------------------------------------------------
# 3. Cleaning and variable construction
# ---------------------------------------------------------------------------

def add_eua_surprise(eua):
    """Surprise = residual of a forecasting model for the EUA log change:
    dlog_t = a + b * cycle_t + c * dlog_{t-1} + e_t."""
    eua = eua.sort_values("date").copy()
    eua["dlog_eua"] = np.log(eua["eua"]).diff()
    eua["dlog_eua_lag"] = eua["dlog_eua"].shift(1)
    ok = eua[["dlog_eua", "dlog_eua_lag", "cycle"]].notna().all(axis=1)
    X = sm.add_constant(eua.loc[ok, ["cycle", "dlog_eua_lag"]])
    fit = sm.OLS(eua.loc[ok, "dlog_eua"], X).fit()
    eua["eua_surprise"] = np.nan
    eua.loc[ok, "eua_surprise"] = fit.resid
    return eua


def make_wide(cds, min_contrib=0):
    """One row per (date, issuer) with one column per tenor.
    10y quotes with fewer than min_contrib dealers are set to NaN."""
    cds = cds.copy()
    bad = (cds["tenor"] == 10) & (cds["n_contrib"] < min_contrib)
    cds.loc[bad, "spread_bp"] = np.nan
    wide = cds.pivot_table(index=["date", "issuer_id"], columns="tenor",
                           values="spread_bp").reset_index()
    wide.columns = ["date", "issuer_id"] + [f"s{int(t)}" for t in wide.columns[2:]]
    wide["level"] = wide["s5"]
    wide["slope"] = wide["s10"] - wide["s5"]
    return wide


def build_cross_section(cds, firms, months=cfg.CS_MONTHS, min_contrib=0, lev_panel=None,
                        min_months=0):
    """Average curve of each firm over the last `months` months (equation 5).
    If monthly leverage is available, the leverage control is its average
    over the same window."""
    wide = make_wide(cds, min_contrib)
    last = wide["date"].max()
    first = last - pd.DateOffset(months=months)
    window = wide[wide["date"] > first].drop(columns="date")
    avg = window.groupby("issuer_id").mean()
    # real data: keep firms with at least min_months of both slope and level
    n_ok = window.dropna(subset=["slope", "level"]).groupby("issuer_id").size()
    avg = avg[avg.index.isin(n_ok[n_ok >= min_months].index)]
    cs = firms.merge(avg.reset_index(), on="issuer_id")
    if lev_panel is not None:
        lev = lev_panel[lev_panel["date"] > first].groupby("issuer_id")["leverage_t"].mean()
        cs = cs.drop(columns="leverage").merge(lev.rename("leverage").reset_index(),
                                                on="issuer_id")
    cs["ci100"] = cs["carbon_intensity"] / 100     # coefficient per 100 tCO2/EUR m
    return cs.dropna(subset=["slope", "level"])


def build_panel_changes(cds, firms, eua, lev_panel=None, min_contrib=0):
    """Monthly changes of slope and level, merged with EUA shocks (equation 6)."""
    wide = make_wide(cds, min_contrib).sort_values(["issuer_id", "date"])
    wide["d_slope"] = wide.groupby("issuer_id")["slope"].diff()
    wide["d_level"] = wide.groupby("issuer_id")["level"].diff()
    for t in cfg.TENORS:
        col = f"s{t}"
        if col in wide:
            wide[f"d_{col}"] = wide.groupby("issuer_id")[col].diff()
    panel = wide.merge(eua[["date", "dlog_eua", "eua_surprise"]], on="date")
    panel = panel.merge(firms[["issuer_id", "sector", "carbon_intensity"]], on="issuer_id")
    panel["ci100"] = panel["carbon_intensity"] / 100
    if lev_panel is not None:
        lev_panel = lev_panel.sort_values(["issuer_id", "date"]).copy()
        lev_panel["d_leverage"] = lev_panel.groupby("issuer_id")["leverage_t"].diff()
        panel = panel.merge(lev_panel[["issuer_id", "date", "d_leverage"]],
                            on=["issuer_id", "date"], how="left")
    else:
        panel["d_leverage"] = 0.0
    return panel.dropna(subset=["d_slope", "d_level", "eua_surprise", "d_leverage"])


def match_pairs(cs, n_groups=3):
    """Within each sector, match every high-carbon firm (top third of CI in its
    sector) to the closest low-carbon firm (bottom third) on leverage, size,
    rating and volatility. Nearest neighbour with replacement."""
    controls = [c for c in ["leverage", "log_size", "rating_num", "asset_vol"]
                if c in cs and cs[c].notna().all() and cs[c].std() > 0]
    z = cs.copy()
    for c in controls:
        z[c + "_z"] = (z[c] - z[c].mean()) / z[c].std()
    zc = [c + "_z" for c in controls]
    pairs = []
    for sec, g in z.groupby("sector"):
        # need enough firms and some carbon spread inside the sector
        if len(g) < 2 * n_groups or g["carbon_intensity"].nunique() < n_groups:
            continue
        q = pd.qcut(g["carbon_intensity"].rank(method="first"), n_groups, labels=False)
        high, low = g[q == n_groups - 1], g[q == 0]
        for _, h in high.iterrows():
            dist = ((low[zc] - h[zc]) ** 2).sum(axis=1)
            l = low.loc[dist.idxmin()]
            row = {"sector": sec, "high": h["issuer_id"], "low": l["issuer_id"],
                   "d_ci": h["carbon_intensity"] - l["carbon_intensity"]}
            for t in cfg.TENORS:
                row[f"d_s{t}"] = h[f"s{t}"] - l[f"s{t}"]
            row["d_slope"] = h["slope"] - l["slope"]
            row["d_level"] = h["level"] - l["level"]
            row["slope_low"] = l["slope"]
            row["level_low"] = l["level"]
            pairs.append(row)
    return pd.DataFrame(pairs)
