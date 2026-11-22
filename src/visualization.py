"""All the figures of the paper and of the slides."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config as cfg
from src import model

BLUE = "#2a78d6"     # low carbon / drift scenario
ORANGE = "#eb6834"   # high carbon / jump scenario
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
    "lines.linewidth": 2, "lines.markersize": 6,
})


def save(fig, name):
    cfg.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.FIG_DIR / f"{name}.pdf")
    fig.savefig(cfg.FIG_DIR / f"{name}.png")
    plt.close(fig)


def fig_term_structure():
    """Figure 1 of the scoping note, in English."""
    T = np.array(cfg.TENORS)
    lo = model.spread_bp(T, delta0=cfg.DELTA_LOW)
    hi = model.spread_bp(T, delta0=cfg.DELTA_HIGH)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(T, lo, "o-", color=BLUE, label="Low carbon intensity")
    ax[0].plot(T, hi, "s-", color=ORANGE, label="High carbon intensity")
    ax[0].fill_between(T, lo, hi, color=ORANGE, alpha=0.12, lw=0)
    ax[0].annotate(f"{hi[-1]-lo[-1]:.0f} bp", (10, (hi[-1] + lo[-1]) / 2),
                   xytext=(-40, 0), textcoords="offset points", color=INK2, va="center")
    ax[0].set(xlabel="Maturity (years)", ylabel="CDS spread (bp)",
              title="(a) Simulated CDS curves", xticks=T)
    ax[0].legend(loc="lower right")
    gap = hi - lo
    bars = ax[1].bar([str(t) for t in T], gap, color=ORANGE, width=0.6)
    for b, g in zip(bars, gap):
        ax[1].text(b.get_x() + b.get_width() / 2, g + 0.6, f"{g:.1f}",
                   ha="center", color=INK2, fontsize=9)
    ax[1].set(xlabel="Maturity (years)", ylabel="High minus low (bp)",
              title="(b) The carbon gap grows with maturity")
    ax[1].grid(axis="x", visible=False)
    save(fig, "fig1_term_structure")


def fig_drift_vs_jump(kappa):
    """Spread gap by maturity under the two readings of transition risk."""
    T = np.linspace(0.5, 10, 60)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for scen, col, lab in [("drift", BLUE, "Gradual drain (drift)"),
                           ("jump", ORANGE, "Abrupt regulatory shock (jump)")]:
        gap = (model.term_structure(cfg.DELTA_HIGH, scen, kappa, tenors=T)
               - model.term_structure(cfg.DELTA_LOW, scen, kappa, tenors=T))
        ax.plot(T, gap, color=col, label=lab)
    ax.axvline(5, color=INK2, lw=0.8, ls="--")
    ax.text(5.15, 22, "5y benchmark:\nsame gap", color=INK2, fontsize=9)
    ax.set(xlabel="Maturity (years)", ylabel="High minus low carbon (bp)",
           title="Same 5y gap, opposite slopes")
    ax.legend(loc="lower right")
    save(fig, "fig2_drift_vs_jump")


def fig_rho(rows):
    rho = [r["rho"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(rho, [100 * r["slope_effect"] for r in rows], color=BLUE,
            label="5-10y slope")
    ax.plot(rho, [100 * r["level_effect"] for r in rows], color=ORANGE,
            label="5y level")
    ax.axvline(cfg.RHO, color=INK2, lw=0.8, ls="--")
    ax.text(cfg.RHO + 0.01, 120, "baseline\n" + r"$\rho=0.4$", color=INK2, fontsize=9)
    ax.set(xlabel=r"Pass-through rate $\rho$", ylabel="Effect, high vs low firm (%)",
           title="Slope effect stays ~3.7x the level effect")
    ax.legend(loc="upper right")
    save(fig, "fig3_rho_sensitivity")


def fig_coef_by_tenor(tenor_res, matched_res):
    """Empirical signature on the simulated panels: regression coefficient by
    tenor (left) and matched pairs difference by tenor (right)."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    styles = [(BLUE, "o", -0.12), (ORANGE, "s", 0.12)]
    for scen, (col, mk, dx) in zip(tenor_res, styles):
        r = tenor_res[scen]
        ax[0].errorbar(r["tenor"] + dx, r["beta"], yerr=1.96 * r["se"], color=col,
                       marker=mk, capsize=3, lw=2, label=scen if scen == "Data" else f"{scen} world")
        m = matched_res[scen]
        m = m[m["var"].str.match(r"d_s[0-9]+$")]
        ten = [int(v[3:]) for v in m["var"]]
        ax[1].errorbar(np.array(ten) + dx, m["mean"], yerr=1.96 * m["se"], color=col, marker=mk,
                       capsize=3, lw=2)
    ax[0].set(xlabel="Maturity (years)", ylabel="bp per +100 tCO2/EUR m",
              title="(a) Carbon coefficient by tenor (eq. 5)", xticks=cfg.TENORS)
    ax[1].set(xlabel="Maturity (years)", ylabel="High minus low, matched (bp)",
              title="(b) Matched pairs within sector", xticks=cfg.TENORS)
    for a in ax:
        a.axhline(0, color=INK2, lw=0.8)
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    save(fig, "fig4_coef_by_tenor")


def fig_eua(eua):
    fig, ax = plt.subplots(2, 1, figsize=(6.5, 4.2), sharex=True,
                           gridspec_kw={"height_ratios": [2, 1.2]})
    ax[0].plot(eua["date"], eua["eua"], color=BLUE)
    ax[0].set(ylabel="EUR / t", title="Simulated EUA price and its surprises")
    s = eua["eua_surprise"]
    ax[1].bar(eua["date"], 100 * s, width=20,
              color=np.where(s > 0, ORANGE, BLUE))
    ax[1].set(ylabel="Surprise (%)")
    ax[1].grid(axis="x", visible=False)
    save(fig, "fig5_eua_surprises")


def fig_power(power):
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for noise, ls in zip(sorted(power["noise_10y"].unique()), ["-", "--"]):
        p = power[power["noise_10y"] == noise]
        ax.plot(p["n_firms"], p["power_slope"], ls, color=BLUE, marker="o",
                label=f"Slope test, 10y noise {noise:.0f} bp")
        ax.plot(p["n_firms"], p["power_level"], ls, color=ORANGE, marker="s",
                label=f"Level test, 10y noise {noise:.0f} bp")
    ax.axhline(0.8, color=INK2, lw=0.8, ls=":")
    ax.set(xlabel="Number of issuers", ylabel=r"Power (reject $\beta\leq 0$ at 5%)",
           title="How many issuers do we need?", ylim=(0, 1.02))
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "fig6_power")
