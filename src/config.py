"""Paths and parameters used everywhere in the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # Refinitiv downloads go here
SIM_DIR = DATA_DIR / "simulated"      # simulated panel goes here
FIG_DIR = ROOT / "outputs" / "figures"
TAB_DIR = ROOT / "outputs" / "tables"

SEED = 42

# CDS tenors (years) used in the whole project
TENORS = [1, 2, 3, 5, 7, 10]

# ----- Calibration from the scoping note (section 2.3) -----
LEV0 = 2.5          # V0 / D
SIGMA = 0.26        # asset volatility
R_FREE = 0.03       # risk-free rate (drift under Q)
RECOVERY = 0.40     # recovery rate
P0 = 80.0           # carbon price today (EUR/t)
G = 0.075           # growth rate of the carbon price per year
RHO = 0.40          # pass-through rate

# Initial net drains that reproduce Table 1 of the scoping note.
# Found with model.calibrate_delta0 (see main.py, step 1).
DELTA_LOW = 0.00049
DELTA_HIGH = 0.00989

# Jump scenario (alternative reading of Blasberg et al. 2024):
# the market expects an abrupt regulatory shock within JUMP_WINDOW years.
JUMP_WINDOW = 3.0

# ----- Simulated panel -----
N_FIRMS = 200
START_DATE = "2019-01-31"
END_DATE = "2024-12-31"
CS_MONTHS = 24          # last months averaged for the cross-section
MIN_CONTRIB = 3         # min number of dealers for a 10y quote to be "real"

# Base carbon intensity (tCO2 per EUR m of assets) and pass-through by sector
SECTORS = {
    "Cement":            {"ci": 250, "rho": 0.30, "share": 0.08},
    "Steel":             {"ci": 200, "rho": 0.30, "share": 0.08},
    "Utilities":         {"ci": 180, "rho": 0.60, "share": 0.14},
    "Airlines":          {"ci": 120, "rho": 0.40, "share": 0.06},
    "Oil & Gas":         {"ci": 100, "rho": 0.50, "share": 0.10},
    "Chemicals":         {"ci": 80,  "rho": 0.40, "share": 0.10},
    "Autos":             {"ci": 30,  "rho": 0.40, "share": 0.12},
    "Retail":            {"ci": 10,  "rho": 0.40, "share": 0.10},
    "Telecom":           {"ci": 8,   "rho": 0.40, "share": 0.12},
    "Tech":              {"ci": 4,   "rho": 0.40, "share": 0.10},
}

# Bootstrap reps and power analysis grid
N_BOOT = 300
POWER_SIMS = 200
POWER_N = [20, 40, 80, 150, 300]
