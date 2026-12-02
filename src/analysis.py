"""Regressions: cross-section (eq. 5), placebo on the 5y level, matched pairs,
panel in changes with EUA surprises (eq. 6), liquidity filter, power analysis."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm

from src import config as cfg
from src import data_processing as dp

CONTROLS = "leverage + log_size + asset_vol + rating_num + C(sector)"


def available_controls(cs, with_sector=True):
    """Controls that exist in the data (no free source for ratings, so
    rating_num is dropped on real data when it is empty)."""
    cols = [c for c in ["leverage", "log_size", "asset_vol", "rating_num"]
            if c in cs and cs[c].notna().all() and cs[c].std() > 0]
    if with_sector:
        cols.append("C(sector)")
    return " + ".join(cols)


# ---------------------------------------------------------------------------
# Cross-section
# ---------------------------------------------------------------------------

def ols_ci(cs, y, controls=None):
    """OLS of y on carbon intensity + controls + sector FE, robust SE."""
    if controls is None:
        controls = available_controls(cs)
    fit = smf.ols(f"{y} ~ ci100 + {controls}", data=cs).fit(cov_type="HC1")
    return {"y": y, "beta": fit.params["ci100"], "se": fit.bse["ci100"],
            "t": fit.tvalues["ci100"], "p_one_sided": 1 - norm.cdf(fit.tvalues["ci100"]),
            "r2": fit.rsquared, "n": int(fit.nobs), "mean_y": cs[y].mean()}


def relative_effects(cs, controls=None):
    """Effect of +100 tCO2/EUR m as a % of the slope and of the level of a
    'clean' firm (bottom third of carbon intensity), like in Table 1.
    The model predicts slope % >> level %."""
    s = ols_ci(cs, "slope", controls)
    l = ols_ci(cs, "level", controls)
    clean = cs[cs["carbon_intensity"] <= cs["carbon_intensity"].quantile(1 / 3)]
    return s["beta"] / clean["slope"].mean(), l["beta"] / clean["level"].mean()


def bootstrap_ratio(cs, n_boot=cfg.N_BOOT, seed=cfg.SEED):
    """Bootstrap (by firm) of relative slope effect minus relative level effect."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        sample = cs.sample(len(cs), replace=True, random_state=rng.integers(1e9))
        if sample["sector"].nunique() < cs["sector"].nunique():
            continue
        rs, rl = relative_effects(sample)
        diffs.append(rs - rl)
    diffs = np.array(diffs)
    rs, rl = relative_effects(cs)
    return {"rel_slope": rs, "rel_level": rl, "diff": rs - rl,
            "ci_low": np.percentile(diffs, 5), "ci_high": np.percentile(diffs, 95),
            "share_positive": (diffs > 0).mean()}


def cross_section_table(cs):
    """Main cross-section results: slope, level placebo, and a version
    without sector FE to show the sector confounding."""
    out = {
        "slope": ols_ci(cs, "slope"),
        "level": ols_ci(cs, "level"),
        "slope_nofe": ols_ci(cs, "slope", available_controls(cs, with_sector=False)),
    }
    out["boot"] = bootstrap_ratio(cs)
    return out


def tenor_by_tenor(cs):
    """Coefficient of carbon intensity on the spread at each tenor."""
    rows = []
    for t in cfg.TENORS:
        r = ols_ci(cs, f"s{t}")
        rows.append({"tenor": t, "beta": r["beta"], "se": r["se"]})
    return pd.DataFrame(rows)


def matched_summary(pairs):
    """Average high minus low difference across matched pairs, by tenor."""
    rows = []
    for col in [f"d_s{t}" for t in cfg.TENORS] + ["d_level", "d_slope"]:
        x = pairs[col]
        rows.append({"var": col, "mean": x.mean(), "se": x.std() / np.sqrt(len(x)),
                     "t": x.mean() / (x.std() / np.sqrt(len(x)))})
    out = pd.DataFrame(rows)
    out.attrs["rel_slope"] = pairs["d_slope"].mean() / pairs["slope_low"].mean()
    out.attrs["rel_level"] = pairs["d_level"].mean() / pairs["level_low"].mean()
    out.attrs["n_pairs"] = len(pairs)
    return out


# ---------------------------------------------------------------------------
# Panel in changes
# ---------------------------------------------------------------------------

def panel_regression(panel, y="d_slope", shock="eua_surprise"):
    """Equation (6). Shock is scaled so that 1 unit = a 10% EUA move.
    Standard errors clustered by month (common shock)."""
    df = panel.copy()
    df["shock"] = df[shock] / 0.10
    df["ci_x_shock"] = df["ci100"] * df["shock"]
    fit = smf.ols(f"{y} ~ ci_x_shock + shock + ci100 + d_leverage", data=df).fit(
        cov_type="cluster", cov_kwds={"groups": df["date"].astype("int64")})
    return {"y": y, "shock": shock, "beta": fit.params["ci_x_shock"],
            "se": fit.bse["ci_x_shock"], "t": fit.tvalues["ci_x_shock"],
            "n": int(fit.nobs)}


def panel_regression_market(panel, y="d_slope"):
    """Equation (6) with month fixed effects and CI x average market move.
    EUA surprises come in risk-on months, and high-carbon names are more
    cyclical: this control removes that credit market beta."""
    df = panel.copy()
    df["ci_x_shock"] = df["ci100"] * df["eua_surprise"] / 0.10
    mkt = df.groupby("date")[["d_level", "d_slope"]].mean().add_prefix("mkt_")
    df = df.join(mkt, on="date")
    df["ci_x_mkt"] = df["ci100"] * df["mkt_d_level"]
    df["ci_x_mkt_slope"] = df["ci100"] * df["mkt_d_slope"]
    fit = smf.ols(f"{y} ~ ci_x_shock + ci100 + d_leverage + ci_x_mkt + ci_x_mkt_slope + C(date)",
                  data=df).fit(cov_type="cluster", cov_kwds={"groups": df["date"].astype("int64")})
    return {"beta": fit.params["ci_x_shock"], "se": fit.bse["ci_x_shock"],
            "t": fit.tvalues["ci_x_shock"], "n": int(fit.nobs)}


def panel_table(panel):
    out = {}
    for y in ["d_slope", "d_level"]:
        for shock in ["eua_surprise", "dlog_eua"]:
            out[(y, shock)] = panel_regression(panel, y, shock)
    return out


# ---------------------------------------------------------------------------
# Power analysis
# ---------------------------------------------------------------------------

def power_analysis(n_list=cfg.POWER_N, noise_list=(4.0, 15.0), n_sims=cfg.POWER_SIMS,
                   seed=cfg.SEED):
    """Share of simulated samples where we reject beta_slope <= 0 at 5%."""
    rng = np.random.default_rng(seed + 1)
    rows = []
    for noise in noise_list:
        for n in n_list:
            rej_slope, rej_level = 0, 0
            for _ in range(n_sims):
                cs = dp.simulate_cross_section(n, rng, noise_10y=noise)
                cs["ci100"] = cs["carbon_intensity"] / 100
                cs["level"] = cs["s5"]
                rs = ols_ci(cs, "slope")
                rl = ols_ci(cs, "level")
                rej_slope += rs["p_one_sided"] < 0.05
                rej_level += rl["p_one_sided"] < 0.05
            rows.append({"noise_10y": noise, "n_firms": n,
                         "power_slope": rej_slope / n_sims,
                         "power_level": rej_level / n_sims})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# LaTeX tables
# ---------------------------------------------------------------------------

def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def fmt(r):
    p = 2 * (1 - norm.cdf(abs(r["t"])))
    return f"{r['beta']:.2f}{stars(p)}", f"({r['se']:.2f})"


def write_cross_section_tex(res_by_scen, path):
    """res_by_scen: {'Drift': cross_section_table(...), 'Jump': ...,
    'Drift, all 10y quotes': ...}"""
    cols = list(res_by_scen)
    lines = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             " & " + " & ".join(cols) + r" \\", r"\midrule"]
    for key, label in [("slope", r"Slope $s^{10y}-s^{5y}$"),
                       ("level", r"Level $s^{5y}$ (placebo)"),
                       ("slope_nofe", r"Slope, no sector FE")]:
        b = [fmt(res_by_scen[c][key]) for c in cols]
        lines.append(label + " & " + " & ".join(x[0] for x in b) + r" \\")
        lines.append(" & " + " & ".join(x[1] for x in b) + r" \\")
    lines.append(r"\midrule")
    rel_s = [f"{100*res_by_scen[c]['boot']['rel_slope']:.0f}\\%" for c in cols]
    rel_l = [f"{100*res_by_scen[c]['boot']['rel_level']:.0f}\\%" for c in cols]
    ci = [f"[{100*res_by_scen[c]['boot']['ci_low']:.0f}, {100*res_by_scen[c]['boot']['ci_high']:.0f}]"
          for c in cols]
    lines.append("Relative slope effect & " + " & ".join(rel_s) + r" \\")
    lines.append("Relative level effect & " + " & ".join(rel_l) + r" \\")
    lines.append(r"Difference, 90\% CI & " + " & ".join(ci) + r" \\")
    lines.append("Firms & " + " & ".join(str(res_by_scen[c]["slope"]["n"]) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines))


def write_panel_tex(res_by_scen, path):
    cols = list(res_by_scen)
    lines = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             " & " + " & ".join(cols) + r" \\", r"\midrule"]
    for key, label in [(("d_slope", "eua_surprise"), r"$\Delta$Slope, EUA surprise"),
                       (("d_level", "eua_surprise"), r"$\Delta$Level, EUA surprise"),
                       (("d_slope", "dlog_eua"), r"$\Delta$Slope, raw $\Delta$EUA"),
                       (("d_level", "dlog_eua"), r"$\Delta$Level, raw $\Delta$EUA")]:
        b = [fmt(res_by_scen[c][key]) for c in cols]
        lines.append(label + " & " + " & ".join(x[0] for x in b) + r" \\")
        lines.append(" & " + " & ".join(x[1] for x in b) + r" \\")
    lines.append(r"\midrule")
    lines.append("Firm-months & " + " & ".join(
        f"{res_by_scen[c][('d_slope', 'eua_surprise')]['n']:,}".replace(",", "\\,") for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines))
