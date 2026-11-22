# Does the Credit Market Price Transition Risk at the Wrong Maturity?

Josh Soussan, Edouard Souied, Nicolas Salapete, Raphaël Hazan (CentraleSupélec - ESSEC)

We add a carbon drain that grows with the carbon price to a Merton (1974) model.
The model says transition risk should show up mostly in the **slope** of the CDS
curve (5y to 10y), not in the 5y level that everybody looks at. A second reading
(abrupt regulatory shock) gives the **same 5y effect but the opposite slope**, so
only the slope can tell the two stories apart. We build the empirical test and
validate it on simulated panels, and the code is ready to run on Refinitiv data.

## Deliverables

| What | Where |
|---|---|
| Scientific paper (5 pages, LaTeX, Overleaf ready) | `paper/main.tex`, compiled in `paper/main.pdf` |
| Business presentation (9 slides, Beamer 16:9) | `slides/slides.tex`, compiled in `slides/slides.pdf` |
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
  refinitiv_loader.py     download from LSEG Workspace (desktop session)
  analysis.py             regressions (eq. 5 and 6), placebo, bootstrap,
                          matched pairs, power analysis, LaTeX tables
  visualization.py        all figures
data/
  universe_example.csv    template for the list of issuers to download
  raw/                    Refinitiv downloads (not in git)
  simulated/              simulated panels (not in git, rebuilt by main.py)
outputs/
  figures/                PDF + PNG figures
  tables/                 LaTeX tables and csv results
  summary.json            key numbers of the last run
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

## Real data (Refinitiv / LSEG Workspace)

1. Open LSEG Workspace on your computer and log in.
2. Create an App Key in Workspace (App Key Generator).
3. Copy `.env.example` to `.env` and put the key in `REFINITIV_APP_KEY`.
   `.env` is in `.gitignore`, it is never pushed.
4. Copy `data/universe_example.csv` to `data/universe.csv` and fill it:
   `equity_ric`, `cds_root` (the CDS RIC root, find it in Workspace), and
   `sector_override` (one of the sectors in `src/config.py`, or any label).
   Check the CDS RIC pattern in `CDS_RIC_TEMPLATE` against a real RIC first.
5. Run

```bash
python main.py --source refinitiv --download
```

The loader writes `data/raw/firms.csv`, `cds.csv` and `eua.csv` in the same format
as the simulated data, then the same analysis runs. Once downloaded, you can rerun
without `--download`.

Input format, if you want to bring your own data instead of Refinitiv:

| File | Columns |
|---|---|
| `firms.csv` | `issuer_id, sector, carbon_intensity, leverage, log_size, asset_vol, rating_num` |
| `cds.csv` | `date, issuer_id, tenor, spread_bp`, optional `n_contrib` (dealers on the quote) |
| `eua.csv` | `date, eua`, optional `cycle` (e.g. gas log change) |

`carbon_intensity` is Scope 1+2 tCO2 per EUR m of total assets.

**Caveats.** The loader could not be tested against a live session while writing
it. Field names (`TR.CO2DirectScope1`, ...) and RICs (`CFI2c1` for EUA,
`TFMBMc1` for TTF gas) are the usual ones but depend on your licence: check them
in the Data Item Browser. Refinitiv does not give the number of dealers behind a
CDS quote, so the 10y liquidity filter is off with real data unless you add a
`n_contrib` column (for example from Markit).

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
