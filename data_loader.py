"""
data_loader.py
=================
Loads, cleans, and preprocesses the IPL Kaggle dataset.
Produces two clean DataFrames: `matches` and `deliveries`.

Usage:
    python data_loader.py
    -- or import in other modules --
    from data_loader import load_data
    matches, deliveries = load_data()
"""

import pandas as pd
import numpy as np
import os
import sys

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MATCHES_PATH = os.path.join(DATA_DIR, "matches.csv")
DELIVERIES_PATH = os.path.join(DATA_DIR, "deliveries.csv")
TEAM_NAME_MAP = {}

# ── Team name normalisation map ────────────────────────────────────────────────
TEAM_NAME_MAP = {
    "Delhi Daredevils": "Delhi Capitals",
    "Deccan Chargers": "Sunrisers Hyderabad",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
    "Kings XI Punjab": "Punjab Kings",
    "Pune Warriors": "Pune Warriors India",
}


def _check_files():
    missing = []
    if not os.path.exists(MATCHES_PATH):
        missing.append("matches.csv")
    if not os.path.exists(DELIVERIES_PATH):
        missing.append("deliveries.csv")
    if missing:
        print("=" * 60)
        print("❌  Missing dataset file(s):", ", ".join(missing))
        print()
        print("📥  Download the IPL dataset from Kaggle:")
        print("    https://www.kaggle.com/datasets/patrickb1912/"
              "ipl-complete-dataset-20082020")
        print()
        print("    Place  matches.csv  and  deliveries.csv  inside:")
        print(f"    {DATA_DIR}/")
        print("=" * 60)
        sys.exit(1)


def load_matches() -> pd.DataFrame:
    """Load and clean the matches DataFrame."""
    df = pd.read_csv(MATCHES_PATH)

    # Standardise column names (lower-snake)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # Parse date
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
        df["season"] = df["date"].dt.year

    # Normalise team names
    for col in ["team1", "team2", "toss_winner", "winner"]:
        if col in df.columns:
            df[col] = df[col].replace(TEAM_NAME_MAP)

    # Drop rows with no result
    df = df[df["result"].notna()]

    return df.reset_index(drop=True)


def load_deliveries() -> pd.DataFrame:
    """Load and clean the deliveries DataFrame."""
    df = pd.read_csv(DELIVERIES_PATH)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df.reset_index(drop=True)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns
    -------
    matches : pd.DataFrame
    deliveries : pd.DataFrame
    """
    _check_files()
    matches = load_matches()
    deliveries = load_deliveries()

    print(f"✅  Loaded matches   : {len(matches):,} rows, "
          f"{matches['season'].nunique()} seasons "
          f"({int(matches['season'].min())}–{int(matches['season'].max())})")
    print(f"✅  Loaded deliveries: {len(deliveries):,} rows")
    return matches, deliveries


def get_summary(matches: pd.DataFrame, deliveries: pd.DataFrame):
    """Print a quick dataset summary."""
    print("\n── Matches ──────────────────────────────────────")
    print(matches.dtypes)
    print(f"\nNull counts:\n{matches.isnull().sum()[matches.isnull().sum() > 0]}")

    print("\n── Deliveries ───────────────────────────────────")
    print(deliveries.dtypes)
    print(f"\nNull counts:\n{deliveries.isnull().sum()[deliveries.isnull().sum() > 0]}")


# ── CLI entry-point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    matches, deliveries = load_data()
    get_summary(matches, deliveries)
