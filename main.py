"""Single entry point. Runs the whole analysis and writes every figure and
table used in the paper and the slides.

    python main.py                          # simulated data (default)
    python main.py --source real --download # download free data + Refinitiv CDS, then run
    python main.py --source real            # rerun on data already in data/raw/
    python main.py --free-only              # only download the free data (no key needed)
    python main.py --fast                   # skip the power analysis

Simulated results go to outputs/ (used by the paper and the slides).
Real data results go to outputs/real/.
"""
import argparse
import json
import shutil
import warnings

import numpy as np
import pandas as pd

from src import config as cfg
from src import model
from src import data_processing as dp
from src import analysis as an
from src import visualization as viz

warnings.filterwarnings("ignore")


def step_theory():
    print("\n[1] Theory: Merton model with a carbon drain")
    low = model.calibrate_delta0([1.4, 20.4, 45.2, 75.8, 87.6, 90.8])
    high = model.calibrate_delta0([1.6, 23.8, 53.4, 92.0, 109.4, 118.9])
    print(f"    delta0 that reproduces Table 1: low = {low:.5f}, high = {high:.5f}")
    kappa = model.calibrate_jump()
    print(f"    jump scenario: intensity = {kappa:.3f} x delta0")
    theory = {}
    for scen in ["drift", "jump"]:
        e = model.slope_level_effects(cfg.DELTA_LOW, cfg.DELTA_HIGH, scen, kappa)
        theory[scen] = e
        print(f"    {scen:5s}: 5y level {100*e['level_effect']:+.0f}%, "
              f"5-10y slope {100*e['slope_effect']:+.0f}%")
    rho_rows = model.rho_sensitivity(np.linspace(0, 0.8, 17))
    viz.fig_term_structure()
    viz.fig_drift_vs_jump(kappa)
    viz.fig_rho(rho_rows)

    # Table 1 of the scoping note, rebuilt
    T = cfg.TENORS
    lo = model.spread_bp(T, delta0=cfg.DELTA_LOW)
    hi = model.spread_bp(T, delta0=cfg.DELTA_HIGH)
    jl = model.term_structure(cfg.DELTA_LOW, "jump", kappa)
    jh = model.term_structure(cfg.DELTA_HIGH, "jump", kappa)
    lines = [r"\begin{tabular}{l" + "r" * len(T) + "}", r"\toprule",
             "Maturity & " + " & ".join(f"{t}y" for t in T) + r" \\", r"\midrule",
             r"\multicolumn{" + str(len(T) + 1) + r"}{l}{\textit{Drift (gradual drain)}} \\",
             "Low carbon & " + " & ".join(f"{x:.1f}" for x in lo) + r" \\",
             "High carbon & " + " & ".join(f"{x:.1f}" for x in hi) + r" \\",
             "Difference & " + " & ".join(f"{x:.1f}" for x in hi - lo) + r" \\",
             r"\midrule",
             r"\multicolumn{" + str(len(T) + 1) + r"}{l}{\textit{Jump (shock within 3 years)}} \\",
             "Low carbon & " + " & ".join(f"{x:.1f}" for x in jl) + r" \\",
             "High carbon & " + " & ".join(f"{x:.1f}" for x in jh) + r" \\",
             "Difference & " + " & ".join(f"{x:.1f}" for x in jh - jl) + r" \\",
             r"\bottomrule", r"\end{tabular}"]
    (cfg.TAB_DIR / "tab_theory.tex").write_text("\n".join(lines))
    return theory, kappa


def get_data(source, scenario, download):
    if source == "simulated":
        return dp.make_simulated_data(scenario)
    if download:
        download_real(with_cds=True)
    return dp.load_raw_data()


def download_real(with_cds=True):
    """Free data first (EEX, EUTL, Yahoo), then the CDS curves (Refinitiv)."""
    from src import free_data_loader
    print("[0] Downloading free data")
    free_data_loader.download_all()
    if with_cds:
        from src import refinitiv_loader
        print("[0] Downloading CDS curves from Refinitiv")
        refinitiv_loader.download_cds()


def step_empirics(firms, cds, eua, lev_panel, label):
    """Full empirical pipeline on one dataset."""
    eua = dp.add_eua_surprise(eua)
    cs = dp.build_cross_section(cds, firms, min_contrib=cfg.MIN_CONTRIB, lev_panel=lev_panel)
    cs_all = dp.build_cross_section(cds, firms, min_contrib=0, lev_panel=lev_panel)
    res = an.cross_section_table(cs)
    res_all = an.cross_section_table(cs_all)
    tenors = an.tenor_by_tenor(cs)
    pairs = dp.match_pairs(cs)
    matched = an.matched_summary(pairs)
    panel = dp.build_panel_changes(cds, firms, eua, lev_panel, min_contrib=cfg.MIN_CONTRIB)
    pan = an.panel_table(panel)
    s, l, b = res["slope"], res["level"], res["boot"]
    print(f"    [{label}] cross-section, {s['n']} firms")
    print(f"      slope beta = {s['beta']:.2f} (t = {s['t']:.1f}),  "
          f"level beta = {l['beta']:.2f} (t = {l['t']:.1f})")
    print(f"      relative: slope {100*b['rel_slope']:+.1f}%, level {100*b['rel_level']:+.1f}%, "
          f"diff 90% CI [{100*b['ci_low']:.1f}, {100*b['ci_high']:.1f}]")
    print(f"      all 10y quotes (no liquidity filter): slope beta = {res_all['slope']['beta']:.2f}")
    print(f"      matched pairs: {matched.attrs['n_pairs']}, d_slope = "
          f"{matched.loc[matched['var']=='d_slope', 'mean'].iloc[0]:.2f}")
    tenors.to_csv(cfg.TAB_DIR / f"tenor_coefs_{label}.csv", index=False)
    matched.to_csv(cfg.TAB_DIR / f"matched_pairs_{label}.csv", index=False)
    ps = pan[("d_slope", "eua_surprise")]
    print(f"      panel: dSlope on CI x EUA surprise = {ps['beta']:.3f} (t = {ps['t']:.1f})")
    return {"cs": res, "cs_all": res_all, "tenors": tenors, "matched": matched,
            "panel": pan, "eua": eua}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["simulated", "real"], default="simulated")
    parser.add_argument("--free-only", action="store_true",
                        help="only download the free data and stop")
    parser.add_argument("--download", action="store_true",
                        help="download from Refinitiv before running")
    parser.add_argument("--fast", action="store_true", help="skip the power analysis")
    args = parser.parse_args()

    if args.free_only:
        download_real(with_cds=False)
        return
    if args.source == "real":
        # keep the simulated results of the paper untouched
        cfg.FIG_DIR = cfg.ROOT / "outputs" / "real" / "figures"
        cfg.TAB_DIR = cfg.ROOT / "outputs" / "real" / "tables"

    cfg.TAB_DIR.mkdir(parents=True, exist_ok=True)
    cfg.FIG_DIR.mkdir(parents=True, exist_ok=True)

    theory, kappa = step_theory()

    print(f"\n[2] Empirics on {args.source} data")
    results = {}
    if args.source == "simulated":
        # two simulated worlds: the market prices a gradual drain, or a jump
        for scen in ["drift", "jump"]:
            data = get_data("simulated", scen, False)
            results[scen.capitalize()] = step_empirics(*data, label=scen)
    else:
        data = get_data("real", None, args.download)
        results["Data"] = step_empirics(*data, label="real")

    print("\n[3] Tables and figures")
    cols = list(results)
    cs_tab = {c: results[c]["cs"] for c in cols}
    first = cols[0]
    cs_tab[f"{first}, all 10y"] = results[first]["cs_all"]
    an.write_cross_section_tex(cs_tab, cfg.TAB_DIR / "tab_cross_section.tex")
    an.write_panel_tex({c: results[c]["panel"] for c in cols}, cfg.TAB_DIR / "tab_panel.tex")
    if True:
        viz.fig_coef_by_tenor({c: results[c]["tenors"] for c in cols},
                              {c: results[c]["matched"] for c in cols})
    viz.fig_eua(results[first]["eua"])

    if args.source == "simulated" and not args.fast:
        print("\n[4] Power analysis (takes a minute)")
        power = an.power_analysis()
        power.to_csv(cfg.TAB_DIR / "power.csv", index=False)
        viz.fig_power(power)
        print(power.to_string(index=False))

    # small json with the key numbers, handy to check the paper against
    summary = {
        "theory": {s: {k: float(v) for k, v in theory[s].items()} for s in theory},
        "kappa": kappa,
        "empirics": {c: {
            "slope_beta": results[c]["cs"]["slope"]["beta"],
            "slope_t": results[c]["cs"]["slope"]["t"],
            "level_beta": results[c]["cs"]["level"]["beta"],
            "level_t": results[c]["cs"]["level"]["t"],
            "rel_slope": results[c]["cs"]["boot"]["rel_slope"],
            "rel_level": results[c]["cs"]["boot"]["rel_level"],
            "diff_ci": [results[c]["cs"]["boot"]["ci_low"], results[c]["cs"]["boot"]["ci_high"]],
            "slope_beta_all_quotes": results[c]["cs_all"]["slope"]["beta"],
            "panel_slope_beta": results[c]["panel"][("d_slope", "eua_surprise")]["beta"],
            "panel_slope_t": results[c]["panel"][("d_slope", "eua_surprise")]["t"],
            "panel_slope_beta_raw": results[c]["panel"][("d_slope", "dlog_eua")]["beta"],
            "panel_level_beta": results[c]["panel"][("d_level", "eua_surprise")]["beta"],
            "matched_d_slope": float(results[c]["matched"].set_index("var").loc["d_slope", "mean"]),
            "matched_d_slope_t": float(results[c]["matched"].set_index("var").loc["d_slope", "t"]),
            "n_pairs": results[c]["matched"].attrs["n_pairs"],
        } for c in cols},
    }
    with open(cfg.TAB_DIR.parent / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    if args.source == "simulated":
        copy_to_latex()
    print(f"\nDone. Figures in {cfg.FIG_DIR}, tables in {cfg.TAB_DIR}.")


def copy_to_latex():
    """Copy figures and tables next to the paper and the slides, so both
    folders can be uploaded to Overleaf as they are."""
    for folder in ["paper", "slides"]:
        for sub, src, pattern in [("figures", cfg.FIG_DIR, "*.pdf"),
                                  ("tables", cfg.TAB_DIR, "*.tex")]:
            dest = cfg.ROOT / folder / sub
            dest.mkdir(parents=True, exist_ok=True)
            for f in src.glob(pattern):
                shutil.copy(f, dest / f.name)


if __name__ == "__main__":
    main()
