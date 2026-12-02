"""Download the CDS curves from Refinitiv / LSEG Workspace (desktop session).
This is the only part of the data that needs a licence; everything else comes
from free_data_loader.py.

Needs:
  - LSEG Workspace (or Eikon) open and logged in on this computer
  - `pip install lseg-data`
  - REFINITIV_APP_KEY in the .env file (see .env.example)

How the CDS RICs are found, for each issuer of data/universe.csv:
  1. a column cds_ric_5y in universe.csv, if filled, is used first
  2. else ask Refinitiv for the primary 5y CDS of the equity (TR.CDSPrimaryCDSRic),
     e.g. VOD.L -> VOD5YEUAM=R
  3. else search "<name> Single Name Credit Default Swap EUR 5 Yr"

A RIC looks like ROOT + tenor + "Y" + clause + "=" + source, e.g. TOTF5YEUAM=MG.
The same CDS is quoted by several sources (=R, =MG, =MP...) that cover different
periods: for TotalEnergies the 5y and 10y go back to 2019 only on =MG, while =R
starts in 2025. So for each tenor we take the source with the most quotes and fill
its gaps with the other sources.

Writes data/raw/cds.csv (date, issuer_id, tenor, spread_bp) with daily quotes
and data/raw/cds_rics.csv (source used and number of quotes per tenor).
"""
import os
import re

import pandas as pd

from src import config as cfg

SOURCES = ["=R", "=", "=MG", "=MP", "=RR", "=FN", "=MT"]


def load_env():
    from dotenv import load_dotenv
    load_dotenv(cfg.ROOT / ".env")
    key = os.getenv("REFINITIV_APP_KEY", "")
    if not key or key == "put_your_key_here":
        raise RuntimeError("REFINITIV_APP_KEY is missing. Put your App Key in the .env file.")
    return {"app_key": key,
            "start": os.getenv("START_DATE", "2019-01-01"),
            "end": os.getenv("END_DATE", "2025-12-31")}


def open_session(app_key):
    """Desktop session: talks to the Workspace app running on this PC."""
    import lseg.data as ld
    session = ld.session.desktop.Definition(app_key=app_key).get_session()
    ld.session.set_default(session)
    session.open()
    return ld


def search_cds(ld, name):
    """Look for a EUR 5y senior CDS RIC by issuer name."""
    try:
        d = ld.discovery.search(query=f"{name} Single Name Credit Default Swap EUR 5 Yr",
                                top=20, select="RIC")
        for ric in d["RIC"]:
            if re.match(r"^[A-Z0-9]+5YEU[A-Z]{2}=", str(ric)):
                return ric
    except Exception:
        pass
    return None


def find_cds_rics(ld, universe):
    """5y CDS RIC of every issuer (manual column, then primary CDS, then search)."""
    found = {}
    if "cds_ric_5y" in universe:
        for _, r in universe.iterrows():
            if str(r["cds_ric_5y"]).strip() not in ("", "nan"):
                found[r["issuer_id"]] = r["cds_ric_5y"].strip()
    todo = universe[~universe["issuer_id"].isin(found)]
    df = ld.get_data(universe=todo["ric"].tolist(), fields=["TR.CDSPrimaryCDSRic"])
    df.columns = ["ric", "cds_ric_5y"]
    df = todo.merge(df, on="ric", how="left")
    for _, r in df.iterrows():
        if isinstance(r["cds_ric_5y"], str) and "5Y" in r["cds_ric_5y"]:
            found[r["issuer_id"]] = r["cds_ric_5y"]
        else:
            ric = search_cds(ld, r["name"])
            if ric:
                found[r["issuer_id"]] = ric
    return found


def split_ric(ric_5y):
    """TOTF5YEUAM=MG -> ('TOTF', 'EUAM')"""
    root, rest = ric_5y.split("5Y", 1)
    return root, rest.split("=")[0]


def issuer_curve(ld, ric_5y, start, end):
    """Daily curve of one issuer, all tenors, sources spliced."""
    root, clause = split_ric(ric_5y)
    rics = [f"{root}{t}Y{clause}{s}" for t in cfg.TENORS for s in SOURCES]
    try:
        h = ld.get_history(universe=rics, fields=["MID_SPREAD"], interval="daily",
                           start=start, end=end)
    except Exception:
        return pd.DataFrame(columns=["date", "tenor", "spread_bp"]), []
    if isinstance(h.columns, pd.MultiIndex):
        h.columns = h.columns.get_level_values(0)
    h = h.apply(pd.to_numeric, errors="coerce")
    rows, info = [], []
    for t in cfg.TENORS:
        cols = [c for c in h.columns if c.startswith(f"{root}{t}Y{clause}=")]
        cols = sorted(cols, key=lambda c: h[c].notna().sum(), reverse=True)
        if not cols or h[cols[0]].notna().sum() == 0:
            continue
        s = h[cols[0]]
        for c in cols[1:]:
            s = s.combine_first(h[c])      # fill gaps with the other sources
        s = s.dropna()
        rows.append(pd.DataFrame({"date": s.index, "tenor": t, "spread_bp": s.values}))
        info.append({"tenor": t, "main_ric": cols[0], "n_quotes": len(s),
                     "first": str(s.index.min())[:10]})
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["date", "tenor", "spread_bp"])
    return out, info


def download_cds(universe_path=cfg.DATA_DIR / "universe.csv"):
    env = load_env()
    universe = pd.read_csv(universe_path, keep_default_na=False)
    print("  opening LSEG Workspace desktop session")
    ld = open_session(env["app_key"])
    try:
        found = find_cds_rics(ld, universe)
        print(f"  CDS RIC found for {len(found)} / {len(universe)} issuers")
        rows, all_info = [], []
        for issuer, ric5 in found.items():
            curve, info = issuer_curve(ld, ric5, env["start"], env["end"])
            curve["issuer_id"] = issuer
            rows.append(curve)
            for i in info:
                all_info.append({"issuer_id": issuer, **i})
            n5 = curve.loc[curve["tenor"] == 5, "date"].nunique()
            n10 = curve.loc[curve["tenor"] == 10, "date"].nunique()
            print(f"    {issuer:6s} {ric5:16s} tenors={curve['tenor'].nunique()} "
                  f"5y={n5} 10y={n10}")
    finally:
        ld.close_session()
    cds = pd.concat(rows, ignore_index=True)
    cds["date"] = pd.to_datetime(cds["date"])
    cfg.RAW_DIR.mkdir(parents=True, exist_ok=True)
    cds[["date", "issuer_id", "tenor", "spread_bp"]].dropna().to_csv(cfg.RAW_DIR / "cds.csv", index=False)
    pd.DataFrame(all_info).to_csv(cfg.RAW_DIR / "cds_rics.csv", index=False)
    print(f"  saved {len(cds)} daily quotes to {cfg.RAW_DIR / 'cds.csv'}")
