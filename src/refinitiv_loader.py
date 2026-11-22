"""Download the CDS curves from Refinitiv / LSEG Workspace (desktop session).
This is the only part of the data that needs a licence; everything else comes
from free_data_loader.py.

Needs:
  - LSEG Workspace (or Eikon) open and logged in on this computer
  - `pip install lseg-data`
  - REFINITIV_APP_KEY in the .env file (see .env.example)

How the CDS RICs are found, for each issuer of data/universe.csv:
  1. ask Refinitiv for the primary 5y CDS of the equity (field TR.CDSPrimaryCDSRic),
     e.g. VOD.L -> VOD5YEUAM=R
  2. replace "5Y" by 1Y, 2Y, 3Y, 7Y, 10Y to get the rest of the curve
  3. if a column cds_ric_5y is filled in universe.csv, it is used instead

Writes data/raw/cds.csv (date, issuer_id, tenor, spread_bp) with daily quotes
and data/raw/cds_rics.csv to check what was found.
"""
import os

import pandas as pd

from src import config as cfg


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


def find_cds_rics(ld, universe):
    """Primary 5y CDS RIC of every issuer."""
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
    return found


def tenor_rics(ric_5y):
    return {t: ric_5y.replace("5Y", f"{t}Y", 1) for t in cfg.TENORS}


def fetch_history(ld, rics, start, end):
    """Daily par mid spread for a list of CDS RICs. First try the TR field,
    then the realtime history (mean of BID and ASK)."""
    try:
        df = ld.get_data(universe=rics, fields=["TR.PARMIDSPREAD.date", "TR.PARMIDSPREAD"],
                         parameters={"SDate": start, "EDate": end, "Frq": "D"})
        df.columns = ["ric", "date", "spread_bp"]
        df = df.dropna()
        if len(df):
            return df
    except Exception as e:
        print(f"    TR.PARMIDSPREAD failed ({e}), trying BID/ASK history")
    out = []
    for ric in rics:
        try:
            h = ld.get_history(universe=ric, fields=["BID", "ASK"], interval="daily",
                               start=start, end=end)
            mid = h.astype(float).mean(axis=1)
            out.append(pd.DataFrame({"ric": ric, "date": mid.index, "spread_bp": mid.values}))
        except Exception:
            pass
    return pd.concat(out).dropna() if out else pd.DataFrame(columns=["ric", "date", "spread_bp"])


def download_cds(universe_path=cfg.DATA_DIR / "universe.csv"):
    env = load_env()
    universe = pd.read_csv(universe_path, keep_default_na=False)
    print("  opening LSEG Workspace desktop session")
    ld = open_session(env["app_key"])
    try:
        found = find_cds_rics(ld, universe)
        print(f"  CDS found for {len(found)} / {len(universe)} issuers")
        rows, all_rics = [], []
        for issuer, ric5 in found.items():
            mapping = tenor_rics(ric5)
            for t, ric in mapping.items():
                all_rics.append({"issuer_id": issuer, "tenor": t, "ric": ric})
            h = fetch_history(ld, list(mapping.values()), env["start"], env["end"])
            back = {v: k for k, v in mapping.items()}
            h["tenor"] = h["ric"].map(back)
            h["issuer_id"] = issuer
            rows.append(h)
            print(f"    {issuer:6s} {ric5:18s} {h['tenor'].nunique()} tenors, {len(h)} quotes")
    finally:
        ld.close_session()
    cds = pd.concat(rows, ignore_index=True)
    cds["date"] = pd.to_datetime(cds["date"])
    cds["spread_bp"] = pd.to_numeric(cds["spread_bp"], errors="coerce")
    cfg.RAW_DIR.mkdir(parents=True, exist_ok=True)
    cds[["date", "issuer_id", "tenor", "spread_bp"]].dropna().to_csv(cfg.RAW_DIR / "cds.csv", index=False)
    pd.DataFrame(all_rics).to_csv(cfg.RAW_DIR / "cds_rics.csv", index=False)
    print(f"  saved {len(cds)} daily quotes to {cfg.RAW_DIR / 'cds.csv'}")
