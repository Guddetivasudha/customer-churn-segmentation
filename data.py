"""Download the Telco churn data, load it into SQLite and build features with SQL."""
from __future__ import annotations

import sqlite3
import urllib.request
from pathlib import Path

import pandas as pd

from .config import DATA_DIR, DATA_URL

SQL_PATH = Path(__file__).with_name("features.sql")
RAW_PATH = DATA_DIR / "Telco-Customer-Churn.csv"


def download() -> Path:
    if not RAW_PATH.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, RAW_PATH)
    return RAW_PATH


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    conn = sqlite3.connect(":memory:")
    try:
        raw.to_sql("raw_customers", conn, index=False)
        return pd.read_sql_query(SQL_PATH.read_text(encoding="utf-8"), conn)
    finally:
        conn.close()


def load() -> pd.DataFrame:
    raw = pd.read_csv(download(), dtype=str)  # keep raw text; SQL does the typing and cleaning
    return build_features(raw)
