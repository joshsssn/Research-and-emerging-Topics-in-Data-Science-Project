"""Download the real data from Refinitiv / LSEG Workspace (desktop session).

Needs:
  - LSEG Workspace (or Eikon) open and logged in on this computer
  - `pip install lseg-data python-dotenv`
  - REFINITIV_APP_KEY in the .env file (see .env.example)
  - data/universe.csv with the issuers (see data/universe_example.csv)

Writes data/raw/firms.csv, cds.csv, eua.csv, leverage_monthly.csv in the same
format as the simulated data, so the rest of the code does not change.

NOTE: RICs and field names below are the usual ones but they change between
products and licences. Check them in Workspace (Data Item Browser) before a
big download and edit the .env / FIELDS dict if needed.
"""
import os

import numpy as np
import pandas as pd

from src import config as cfg

# Refinitiv fields for the fundamentals (edit here if your licence differs)
FIELDS = {
    "TR.TRBCIndustryGroup": "sector",
    "TR.TotalDebtOutstanding": "total_debt",
    "TR.CompanyMarketCap": "market_cap",
    "TR.TotalAssetsReported": "total_assets",
    "TR.Revenue": "revenue",
    "TR.CO2DirectScope1": "scope1",
    "TR.CO2IndirectScope2": "scope2",
    "TR.IssuerRating": "rating",
}

# S&P style rating to number (1 = AAA ... 10 = B and below)
RATING_MAP = {"AAA": 1, "AA+": 2, "AA": 2, "AA-": 2, "A+": 3, "A": 3, "A-": 4,
              "BBB+": 5, "BBB": 6, "BBB-": 7, "BB+": 8, "BB": 8, "BB-": 9}


def load_env():
    """Read the .env file at the project root."""
    from dotenv import load_dotenv
    load_dotenv(cfg.ROOT / ".env")
    key = os.getenv("REFINITIV_APP_KEY", "")
    if not key or key == "put_your_key_here":
        raise RuntimeError("REFINITIV_APP_KEY is missing. Copy .env.example to .env "
                           "and put your App Key in it.")
    return {
        "app_key": key,
        "cds_template": os.getenv("CDS_RIC_TEMPLATE", "{root}{tenor}YEUAM=MP"),
        "eua_ric": os.getenv("EUA_RIC", "CFI2c1"),
        "start": os.getenv("START_DATE", cfg.START_DATE),
        "end": os.getenv("END_DATE", cfg.END_DATE),
    }


def open_session(app_key):
    """Desktop session: talks to the Workspace app running on this PC."""
    import lseg.data as ld
    session = ld.session.desktop.Definition(app_key=app_key).get_session()
    ld.session.set_default(session)
    session.open()
    return ld


def cds_rics(universe, template):
    """One RIC per (issuer, tenor), built from the template in .env."""
    rows = []
    for _, r in universe.iterrows():
        for t in cfg.TENORS:
            rows.append({"issuer_id": r["issuer_id"], "tenor": t,
                         "ric": template.format(root=r["cds_root"], tenor=t)})
    return pd.DataFrame(rows)


def fetch_cds(ld, universe, env):
    """Daily mid CDS spreads for every issuer and tenor."""
    rics = cds_rics(universe, env["cds_template"])
    out = []
    for issuer, g in rics.groupby("issuer_id"):
        try:
            h = ld.get_history(universe=g["ric"].tolist(), fields=["BID", "ASK"],
                               interval="daily", start=env["start"], end=env["end"])
        except Exception as e:  # one bad RIC should not stop the whole download
            print(f"  skip {issuer}: {e}")
            continue
        for ric, tenor in zip(g["ric"], g["tenor"]):
            if isinstance(h.columns, pd.MultiIndex):
                if ric not in h.columns.get_level_values(0):
                    continue
                sub = h[ric]
            else:
                sub = h
            mid = sub[["BID", "ASK"]].astype(float).mean(axis=1)
            df = pd.DataFrame({"date": mid.index, "issuer_id": issuer,
                               "tenor": tenor, "spread_bp": mid.values})
            out.append(df.dropna())
    cds = pd.concat(out, ignore_index=True)
    # we do not get the number of dealers from this call: mark every quote as ok.
    # if you have Markit composite depth, put it in this column.
    cds["n_contrib"] = 10
    return cds


def fetch_eua(ld, env):
    h = ld.get_history(universe=env["eua_ric"], fields=["TRDPRC_1"],
                       interval="daily", start=env["start"], end=env["end"])
    eua = h.reset_index()
    eua.columns = ["date", "eua"]
    eua["eua"] = eua["eua"].astype(float)
    eua = eua.set_index("date").resample("ME").last().reset_index()
    # cycle variable for the surprise model: TTF gas futures log change
    try:
        gas = ld.get_history(universe=os.getenv("GAS_RIC", "TFMBMc1"), fields=["TRDPRC_1"],
                             interval="daily", start=env["start"], end=env["end"])
        gas = gas.reset_index()
        gas.columns = ["date", "gas"]
        gas = gas.set_index("date").resample("ME").last()
        gas["cycle"] = np.log(gas["gas"].astype(float)).diff()
        eua = eua.merge(gas["cycle"].reset_index(), on="date", how="left")
    except Exception as e:
        print(f"  no gas series ({e}), surprise model will use EUA lags only")
        eua["cycle"] = 0.0
    return eua


def fetch_fundamentals(ld, universe):
    eq = universe["equity_ric"].tolist()
    df = ld.get_data(universe=eq, fields=list(FIELDS))
    df.columns = ["equity_ric"] + list(FIELDS.values())
    df = universe.merge(df, on="equity_ric", how="left")
    for c in ["total_debt", "market_cap", "total_assets", "revenue", "scope1", "scope2"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    firms = pd.DataFrame({"issuer_id": df["issuer_id"]})
    firms["sector"] = df["sector_override"] if "sector_override" in df else df["sector"]
    # carbon intensity: Scope 1+2 (tCO2) per EUR m of total assets, like the model
    firms["carbon_intensity"] = (df["scope1"] + df["scope2"]) / (df["total_assets"] / 1e6)
    firms["leverage"] = df["total_debt"] / (df["total_debt"] + df["market_cap"])
    firms["log_size"] = np.log(df["total_assets"] / 1e6)
    firms["rating_num"] = df["rating"].map(RATING_MAP).fillna(10)
    firms["asset_vol"] = np.nan
    return firms


def fetch_equity_vol(ld, universe, env, firms):
    """Asset volatility proxy = equity vol * (1 - leverage)."""
    vols = {}
    for _, r in universe.iterrows():
        try:
            h = ld.get_history(universe=r["equity_ric"], fields=["TRDPRC_1"],
                               interval="daily", start=env["start"], end=env["end"])
            ret = np.log(h.iloc[:, 0].astype(float)).diff()
            vols[r["issuer_id"]] = ret.std() * np.sqrt(252)
        except Exception:
            vols[r["issuer_id"]] = np.nan
    firms["asset_vol"] = firms["issuer_id"].map(vols) * (1 - firms["leverage"])
    firms["asset_vol"] = firms["asset_vol"].fillna(firms["asset_vol"].median())
    return firms


def download_all(universe_path=cfg.DATA_DIR / "universe.csv"):
    env = load_env()
    universe = pd.read_csv(universe_path)
    print(f"Opening Workspace desktop session ({len(universe)} issuers)...")
    ld = open_session(env["app_key"])
    try:
        cfg.RAW_DIR.mkdir(parents=True, exist_ok=True)
        print("  fundamentals")
        firms = fetch_fundamentals(ld, universe)
        firms = fetch_equity_vol(ld, universe, env, firms)
        print("  CDS curves")
        cds = fetch_cds(ld, universe, env)
        print("  EUA")
        eua = fetch_eua(ld, env)
    finally:
        ld.close_session()
    firms.to_csv(cfg.RAW_DIR / "firms.csv", index=False)
    cds.to_csv(cfg.RAW_DIR / "cds.csv", index=False)
    eua.to_csv(cfg.RAW_DIR / "eua.csv", index=False)
    print(f"Saved raw data to {cfg.RAW_DIR}")
