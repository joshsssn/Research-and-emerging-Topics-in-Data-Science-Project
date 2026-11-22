"""Download everything that is free (no Refinitiv key needed).

  - EUA price: official EEX primary auction results (about 210 auctions a year)
  - Gas (cycle variable): TTF front month futures from Yahoo Finance
  - Verified emissions: EU Transaction Log, via the EUETS.INFO data package on
    Zenodo. Installations are linked to our issuers with the account holder name
    (column eutl_pattern of data/universe.csv, a regex, case insensitive)
  - Equity prices, balance sheet, market cap: Yahoo Finance (yfinance)

Writes data/raw/firms.csv, eua.csv, leverage_monthly.csv, emissions.csv.
Only the CDS curves are left for refinitiv_loader.py.

Known limits:
  - EUTL only covers the EEA (+ Northern Ireland). Since 2021 UK sites are in the
    UK ETS, so BP, Shell, SSE, Centrica... are under-counted.
  - Installations are linked with the CURRENT account holder, so a plant sold in
    2022 counts for the buyer in all years.
  - Yahoo only gives the last 4 annual balance sheets.
"""
import io
import json
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from src import config as cfg

EXT_DIR = cfg.DATA_DIR / "external"     # big downloads, cached, not in git
ZENODO_CONCEPT = "20509230"             # EUETS.INFO data package, all versions
EEX_URL = ("https://www.eex.com/fileadmin/EEX/Downloads/Markets/Environmentals/"
           "EUA_Emission_Spot_Primary_Market_Auction_Report/Archive_Reports/"
           "emission-spot-primary-market-auction-report-2012-2025-data.zip")
HEADERS = {"User-Agent": "Mozilla/5.0 (research project)"}


def download(url, path):
    """Download a file once and keep it in data/external."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {path.name} ...")
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req) as r, open(path, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    return path


# ---------------------------------------------------------------------------
# EUA price (EEX auctions)
# ---------------------------------------------------------------------------

def read_eex_year(raw):
    """One yearly EEX report -> DataFrame(date, price). The header row is the
    one that contains 'Date'."""
    x = pd.read_excel(io.BytesIO(raw), header=None)
    h = [i for i in range(20) if "Date" in [str(c).strip() for c in x.iloc[i]]][0]
    df = x.iloc[h + 1:].copy()
    df.columns = [str(c).strip() for c in x.iloc[h]]
    price_col = [c for c in df.columns if c.startswith("Auction Price")][0]
    # T2PA / T3PA = general EUA auctions, EAA = aviation allowances (dropped)
    df = df[df["Contract"].astype(str).str.match(r"T\dPA")]
    return pd.DataFrame({"date": pd.to_datetime(df["Date"]),
                         "eua": pd.to_numeric(df[price_col], errors="coerce")}).dropna()


def fetch_eua():
    path = download(EEX_URL, EXT_DIR / "eex_auctions_2012_2025.zip")
    z = zipfile.ZipFile(path)
    parts = [read_eex_year(z.read(n)) for n in z.namelist() if n.endswith((".xls", ".xlsx"))]
    eua = pd.concat(parts).groupby("date")["eua"].mean().reset_index()
    return eua.sort_values("date")


# ---------------------------------------------------------------------------
# Gas, as the observable cycle variable of the EUA surprise model
# ---------------------------------------------------------------------------

def fetch_cycle(start, end):
    import yfinance as yf
    gas = yf.download(os.getenv("GAS_TICKER", "TTF=F"), start=start, end=end,
                      progress=False, auto_adjust=True)["Close"].squeeze()
    gas = gas.resample("ME").last()
    return pd.DataFrame({"date": gas.index, "cycle": np.log(gas.values).ravel()}).assign(
        cycle=lambda d: d["cycle"].diff())


# ---------------------------------------------------------------------------
# Emissions (EUTL)
# ---------------------------------------------------------------------------

def fetch_eutl_zip():
    """Latest EUETS.INFO data package from Zenodo (~530 MB, downloaded once)."""
    path = EXT_DIR / "eutl.zip"
    if path.exists():
        return path
    req = urllib.request.Request(
        f"https://zenodo.org/api/records/{ZENODO_CONCEPT}/versions/latest", headers=HEADERS)
    meta = json.load(urllib.request.urlopen(req))
    url = meta["files"][0]["links"]["self"]
    return download(url, path)


def eutl_emissions(universe, years):
    """Verified emissions (tCO2) per issuer and year."""
    z = zipfile.ZipFile(fetch_eutl_zip())
    comp = pd.read_csv(z.open("compliance.csv"), usecols=["installation_id", "year", "verified"])
    comp = comp[comp["year"].isin(years)].dropna(subset=["verified"])
    link = pd.read_csv(z.open("link_installation_account.csv"))
    holders = pd.read_csv(z.open("link_account_holder.csv"))
    names = pd.read_csv(z.open("account_holders.csv"), usecols=["id", "name"])
    inst = (link.merge(holders, on="account_id")
                .merge(names, left_on="holder_id", right_on="id")
                [["installation_id", "name"]].drop_duplicates("installation_id"))
    comp = comp.merge(inst, on="installation_id")
    comp["name"] = comp["name"].astype(str)

    rows = []
    for _, r in universe.iterrows():
        pattern = str(r.get("eutl_pattern", "") or "")
        if pattern and pattern != "nan":
            hit = comp[comp["name"].str.contains(pattern, regex=True, case=False)]
        else:
            hit = comp.iloc[0:0]
        by_year = hit.groupby("year")["verified"].sum()
        for y in years:
            rows.append({"issuer_id": r["issuer_id"], "year": y,
                         "verified_t": by_year.get(y, 0.0),
                         "n_installations": int((hit["year"] == y).sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Equity and balance sheet (Yahoo)
# ---------------------------------------------------------------------------

def eur_rate(ccy):
    """How many EUR for 1 unit of ccy (latest rate, good enough for ratios)."""
    import yfinance as yf
    if ccy in (None, "EUR"):
        return 1.0
    px = yf.download(f"{ccy}EUR=X", period="5d", progress=False, auto_adjust=True)["Close"]
    return float(px.squeeze().dropna().iloc[-1])


def balance_row(bs, names):
    for n in names:
        if n in bs.index:
            return bs.loc[n].dropna()
    return pd.Series(dtype=float)


def fetch_firm(row, start, end, fx_cache):
    """Monthly leverage + firm level controls for one issuer."""
    import yfinance as yf
    t = yf.Ticker(row["yahoo"])
    info = t.info
    px = t.history(start=start, end=end, auto_adjust=False)["Close"]
    if px.empty:
        raise ValueError("no prices")
    px.index = px.index.tz_localize(None)

    # prices of London stocks are in pence
    q_ccy = info.get("currency", "EUR")
    scale = 0.01 if q_ccy == "GBp" else 1.0
    q_ccy = "GBP" if q_ccy == "GBp" else q_ccy
    f_ccy = info.get("financialCurrency", q_ccy)
    for c in (q_ccy, f_ccy):
        if c not in fx_cache:
            fx_cache[c] = eur_rate(c)

    # market cap through time = implied number of shares x price
    shares = info.get("impliedSharesOutstanding") or info.get("sharesOutstanding")
    mcap = px * scale * shares * fx_cache[q_ccy]                  # EUR

    bs = t.balance_sheet
    # a few firms have no "Total Debt" line on Yahoo: fall back on liabilities
    debt = balance_row(bs, ["Total Debt", "Long Term Debt And Capital Lease Obligation",
                            "Total Liabilities Net Minority Interest"]) * fx_cache[f_ccy]
    assets = balance_row(bs, ["Total Assets"]) * fx_cache[f_ccy]
    if debt.empty or assets.empty:
        raise ValueError("no balance sheet")
    debt.index, assets.index = pd.to_datetime(debt.index), pd.to_datetime(assets.index)

    # debt known at each month: last annual report before, else the oldest one
    monthly = mcap.resample("ME").last().to_frame("mcap")
    d = debt.sort_index()
    monthly["debt"] = [d[d.index <= m].iloc[-1] if (d.index <= m).any() else d.iloc[0]
                       for m in monthly.index]
    monthly["leverage_t"] = monthly["debt"] / (monthly["debt"] + monthly["mcap"])

    ret = np.log(px).diff().dropna()
    eq_vol = ret[ret.index > ret.index.max() - pd.DateOffset(years=2)].std() * np.sqrt(252)
    lev = monthly["leverage_t"].iloc[-24:].mean()
    a = assets.sort_index()
    total_assets = a[a.index <= pd.Timestamp(end)].iloc[-1] if (a.index <= pd.Timestamp(end)).any() else a.iloc[0]
    firm = {"issuer_id": row["issuer_id"], "sector": row["sector"],
            "leverage": lev, "asset_vol": eq_vol * (1 - lev),
            "log_size": np.log(total_assets / 1e6), "total_assets_eur_m": total_assets / 1e6,
            "rating_num": np.nan}
    lev_panel = monthly.reset_index().rename(columns={"Date": "date", "index": "date"})
    lev_panel["issuer_id"] = row["issuer_id"]
    return firm, lev_panel[["issuer_id", "date", "leverage_t"]]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def download_all(universe_path=cfg.DATA_DIR / "universe.csv"):
    from dotenv import load_dotenv
    load_dotenv(cfg.ROOT / ".env")
    start = os.getenv("START_DATE", "2019-01-01")
    end = os.getenv("END_DATE", "2025-12-31")
    universe = pd.read_csv(universe_path, keep_default_na=False)
    cfg.RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("  EUA auction prices (EEX)")
    eua = fetch_eua()
    eua = eua[(eua["date"] >= start) & (eua["date"] <= end)]
    eua = eua.set_index("date").resample("ME").last().reset_index()
    eua = eua.merge(fetch_cycle(start, end), on="date", how="left")
    eua["cycle"] = eua["cycle"].fillna(0.0)

    print(f"  equity and balance sheets for {len(universe)} issuers (Yahoo)")
    firms, panels, fx_cache = [], [], {}
    for _, row in universe.iterrows():
        try:
            f, p = fetch_firm(row, start, end, fx_cache)
            firms.append(f)
            panels.append(p)
        except Exception as e:
            print(f"    skip {row['issuer_id']} ({row['yahoo']}): {e}")
    firms = pd.DataFrame(firms)
    lev_panel = pd.concat(panels, ignore_index=True)

    print("  verified emissions (EU Transaction Log)")
    end_year = pd.Timestamp(end).year
    years = list(range(pd.Timestamp(start).year, end_year + 1))
    em = eutl_emissions(universe, years)
    # carbon intensity: average of the last 2 reported years, per EUR m of assets
    reported = sorted(em.loc[em["verified_t"] > 0, "year"].unique())[-2:]
    last = em[em["year"].isin(reported)]
    avg = last.groupby("issuer_id")["verified_t"].mean().rename("emissions_t")
    firms = firms.merge(avg.reset_index(), on="issuer_id", how="left")
    firms["carbon_intensity"] = firms["emissions_t"].fillna(0) / firms["total_assets_eur_m"]

    firms.to_csv(cfg.RAW_DIR / "firms.csv", index=False)
    lev_panel.to_csv(cfg.RAW_DIR / "leverage_monthly.csv", index=False)
    eua.to_csv(cfg.RAW_DIR / "eua.csv", index=False)
    em.to_csv(cfg.RAW_DIR / "emissions.csv", index=False)
    print(f"  saved {len(firms)} firms, {len(eua)} months of EUA to {cfg.RAW_DIR}")
    return firms, eua, lev_panel
