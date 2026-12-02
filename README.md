# Does the Credit Market Price Transition Risk at the Wrong Maturity?

Josh Soussan, Edouard Souied, Nicolas Salapete, Raphaël Hazan (CentraleSupélec - ESSEC)

We add a carbon drain that grows with the carbon price to a Merton (1974) model.
The model says transition risk should show up mostly in the **slope** of the CDS
curve (5y to 10y), not in the 5y level that everybody looks at. A second reading
(abrupt regulatory shock) gives the **same 5y effect but the opposite slope**, so
only the slope can tell the two stories apart. We build the empirical test and
validate it on simulated panels, then run it on 80 European issuers (Refinitiv CDS,
EU ETS verified emissions, EEX auction prices). On real data we find no robust carbon
effect at any maturity, only a weak steepening on carbon price news.

## Deliverables

| What | Where |
|---|---|
| Scientific paper (5 pages, LaTeX, Overleaf ready) | `paper/main.tex`, compiled in `paper/main.pdf` |
| Business presentation (10 slides with title, Beamer 16:9) | `slides/slides.tex`, compiled in `slides/slides.pdf` |
| Code | `main.py` + `src/` |
| Scoping note we started from | `docs/scoping_note.pdf` |

## Repo structure

```
main.py                   single entry point, runs everything
src/
  config.py               paths and all parameters (calibration, sectors, sample)
  model.py                Merton model with carbon drain, jump variant, calibration
  data_processing.py      simulated panel, loading of Refinitiv files, cleaning,
                          cross-section, panel of changes, EUA surprises, matching
  free_data_loader.py     free data: EEX auctions, EUTL emissions, Yahoo
  refinitiv_loader.py     CDS curves from LSEG Workspace (desktop session)
  analysis.py             regressions (eq. 5 and 6), placebo, bootstrap,
                          matched pairs, power analysis, LaTeX tables
  visualization.py        all figures
data/
  universe.csv            the 116 issuers (tickers, RICs, sector, EUTL pattern)
  raw/                    real data downloads (not in git)
  external/               big cached downloads, EUTL and EEX (not in git)
  simulated/              simulated panels (not in git, rebuilt by main.py)
outputs/
  figures/                PDF + PNG figures
  tables/                 LaTeX tables and csv results
  summary.json            key numbers of the last run
  real/                   same outputs on real data (not in git)
paper/                    paper (figures/ and tables/ are copied by main.py)
slides/                   slides (same)
```

## Install

Python 3.10 or newer.

```bash
pip install -r requirements.txt
# only for real data:
pip install -r requirements-refinitiv.txt
```

## Run

```bash
python main.py            # simulated data, full run (about 1.5 min)
python main.py --fast     # same without the power analysis (about 45 s)
```

This does, in order:

1. **Theory.** Calibrates the carbon drain on Table 1 of the scoping note, computes
   the drift and jump term structures and the sensitivity to the pass-through rate.
2. **Empirics.** Simulates two panels of 200 issuers over 2019-2024 (one where the
   market prices a slow drain, one where it prices a regulatory shock), then runs
   the cross-section with the 5y placebo, the tenor-by-tenor regression, the matched
   pairs, the panel on EUA surprises and the liquidity filter.
3. **Outputs.** Writes figures and tables to `outputs/` and copies them to `paper/`
   and `slides/`.
4. **Power analysis.** How many issuers we need to detect the slope effect.

The seed is fixed in `src/config.py`, so the numbers in the paper are reproduced
exactly. To rebuild the PDFs after a run:

```bash
cd paper  && pdflatex main && bibtex main && pdflatex main && pdflatex main
cd slides && pdflatex slides && pdflatex slides
```

On Overleaf, upload the content of `paper/` (or `slides/`) as is.

## Real data

Only the CDS curves need a licence. Everything else is free and downloaded
automatically:

| Data | Source | Code |
|---|---|---|
| CDS curves 1, 2, 3, 5, 7, 10y | Refinitiv / LSEG Workspace (your App Key) | `refinitiv_loader.py` |
| EUA price | EEX primary auction results, 2012-2025 (~210 auctions a year) | `free_data_loader.py` |
| Verified emissions per installation | EU Transaction Log, EUETS.INFO data package on Zenodo (~530 MB, downloaded once) | `free_data_loader.py` |
| Gas price (cycle variable) | TTF front month, Yahoo Finance | `free_data_loader.py` |
| Equity prices, market cap, debt, total assets | Yahoo Finance | `free_data_loader.py` |

The list of issuers is `data/universe.csv` (116 European names with CDS, from cement
to tech). For each one it gives the Yahoo ticker, the Refinitiv RIC of the equity,
the sector, and `eutl_pattern`: a regex (case insensitive) on the name of the EUTL
account holders, used to link installations to the group (e.g. `ArcelorMittal`
catches ArcelorMittal France, Bremen, Poland...). Empty pattern = no EU ETS site.

### What you have to do

1. Open LSEG Workspace on your computer and log in.
2. Put your App Key in `.env` (`REFINITIV_APP_KEY=...`). `.env` is never pushed.
3. Run

```bash
pip install -r requirements-refinitiv.txt
python main.py --source real --download
```

That's it. The CDS RICs are found automatically: for each equity RIC the loader asks
Refinitiv for its primary 5y CDS (`TR.CDSPrimaryCDSRic`, e.g. `VOD5YEUAM=R`), or
searches by name if that field is empty. The same CDS is quoted by several sources
(`=R`, `=MG`, `=MP`...) that cover different periods: for TotalEnergies the 5y and 10y
only go back to 2019 on `=MG`. So for each tenor the loader takes the source with the
most quotes and fills its gaps with the others. If one issuer is not found, put its 5y
CDS RIC in a `cds_ric_5y` column of `universe.csv`. The source used per tenor is saved
in `data/raw/cds_rics.csv`. The CDS download takes about 30 minutes.

Results go to `outputs/real/` so the simulated results of the paper are never
overwritten. Once downloaded, rerun without `--download`. To get only the free data
(no key needed): `python main.py --free-only`.

### Files written in `data/raw/`

| File | Columns |
|---|---|
| `firms.csv` | `issuer_id, sector, carbon_intensity, leverage, log_size, asset_vol, rating_num, emissions_t, total_assets_eur_m` |
| `cds.csv` | `date, issuer_id, tenor, spread_bp` (daily), optional `n_contrib` |
| `eua.csv` | `date, eua, cycle` (monthly) |
| `leverage_monthly.csv` | `issuer_id, date, leverage_t` |
| `emissions.csv` | `issuer_id, year, verified_t, n_installations` |

`carbon_intensity` is verified emissions (tCO2, average of the last 2 reported years)
per EUR m of total assets. Any other data source works if it writes these files.

### Caveats

- 20 of the 116 issuers have no CDS in Refinitiv (e.g. Voestalpine, SSAB, Yara,
  Ryanair) and RWE, Neste, Evonik or easyJet have no usable history. Issuers with less
  than 12 months of 5y and 10y quotes over the last 24 months are dropped: 80 remain.
- Refinitiv does not give the number of dealers behind a CDS quote. As a proxy, the
  liquidity filter counts the distinct daily 10y quotes in each month: a 10y quote
  that moves fewer than 3 times in a month is treated as filled by the provider. On
  the real data it only flags 1% of months, because spliced sources fill the gaps.
- The EUTL only covers the EEA: UK sites (BP, Shell, SSE, Centrica) are missing since
  2021. Installations are linked to their current owner for all years.
- No free source for ratings, so the rating control is dropped on real data.
- Yahoo gives the last 4 annual balance sheets; older months use the oldest one.

## Main results (real data, 80 issuers, 2019-2025)

| | Coefficient (bp per 100 tCO2/EUR m) | t |
|---|---|---|
| Slope 5-10y, cross-section | -0.99 | -1.0 |
| 5y level, cross-section | -2.16 | -1.2 |
| Δslope on CI x 10% EUA surprise | +0.65 | 1.7 |
| same, with month FE and CI x market move | +0.47 | 1.5 |
| Δlevel on CI x 10% EUA surprise | -1.15 | -2.5 |
| same, with month FE and CI x market move | -0.46 | -1.7 |

No robust carbon effect on CDS curves, at any maturity. Carbon price surprises steepen
the curve of heavy emitters, with the sign of the gradual drain view, but weakly, and
most of the level response is credit beta: EUA surprises fall in risk-on months
(correlation -0.46 with the average change in 5y spreads). Results are stable without
UK issuers, with EU ETS emitters only and without utilities
(`outputs/real/tables/tab_robust.tex`, also in `paper/tables/tab_real.tex`). With 80
issuers we are below the 90 to 150 the power analysis asks for.

## Main results (simulated data, seed 42)

| | Drift world | Jump world |
|---|---|---|
| Theory: 5y level effect | +21% | +21% |
| Theory: 5-10y slope effect | +80% | -60% |
| Slope coefficient (bp per 100 tCO2/EUR m) | +4.8 (t = 4.4) | -2.9 (t = -2.7) |
| 5y level coefficient | +5.8 | +7.8 |
| Δslope on CI x 10% EUA surprise | +0.65 (t = 4.0) | -0.01 |

Keeping provider-filled 10y quotes cuts the drift slope coefficient from 4.8 to
3.1 bp; raw EUA changes instead of surprises bias the panel estimate down by 25%.
About 90 to 150 issuers give 80% power for the slope test. These results validate
the design; they are not evidence on real markets yet.
