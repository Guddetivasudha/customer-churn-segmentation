import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("CHURN_DATA_DIR", ROOT / "data"))
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
SEED = 42

DATA_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/"
            "Telco-Customer-Churn.csv")

N_SEGMENTS = 5
SEGMENT_FEATURES = ["tenure", "n_services", "monthly_charges", "contract_months", "auto_pay"]

# Retention campaign assumptions (stated so they can be changed and re-run):
OFFER_COST_MONTHS = 1.0  # targeted customers get one month free
SAVE_RATE = 0.30  # share of targeted would-be churners the offer keeps
VALUE_MONTHS = 12  # revenue horizon counted for a saved customer
