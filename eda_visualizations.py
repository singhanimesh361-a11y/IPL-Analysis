"""
eda_visualizations.py
========================
Exploratory Data Analysis and Visualizations.

Charts produced (saved to outputs/):
  1.  matches_per_season.png       – bar chart
  2.  top10_venues.png             – horizontal bar
  3.  toss_decision.png            – pie chart
  4.  toss_win_match_win.png       – grouped bar
  5.  win_by_type.png              – pie (runs vs wickets)
  6.  top_winners.png              – bar chart
  7.  runs_per_season.png          – line chart

Usage:
    python eda_visualizations.py
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from data_loader import load_data   # type: ignore  (same directory)

# ── Config ─────────────────────────────────────────────────────────────────────
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
ACCENT = "#E8542A"  # IPL orange


def _save(fig, name: str):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  💾  Saved → {path}")


# ── 1. Matches per season ──────────────────────────────────────────────────────
def plot_matches_per_season(matches: pd.DataFrame):
    counts = matches.groupby("season").size()
    fig, ax = plt.subplots(figsize=(12, 5))
    counts.plot(kind="bar", ax=ax, color=ACCENT, edgecolor="white", width=0.7)
    ax.set_title("IPL Matches Played per Season", fontsize=15, fontweight="bold")
    ax.set_xlabel("Season")
    ax.set_ylabel("Number of Matches")
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    plt.xticks(rotation=45)
    _save(fig, "matches_per_season.png")


# ── 2. Top 10 venues ───────────────────────────────────────────────────────────
def plot_top_venues(matches: pd.DataFrame, top_n: int = 10):
    top = matches["venue"].value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=(10, 6))
    top.sort_values().plot(kind="barh", ax=ax, color=ACCENT)
    ax.set_title(f"Top {top_n} IPL Venues by Matches Hosted", fontsize=14, fontweight="bold")
    ax.set_xlabel("Matches Hosted")
    _save(fig, "top10_venues.png")


# ── 3. Toss decision breakdown ─────────────────────────────────────────────────
def plot_toss_decision(matches: pd.DataFrame):
    counts = matches["toss_decision"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(counts, labels=counts.index, autopct="%1.1f%%",
           colors=["#E8542A", "#1C3F6E"], startangle=140,
           wedgeprops={"edgecolor": "white", "linewidth": 2})
    ax.set_title("Toss Decision: Field vs Bat", fontsize=14, fontweight="bold")
    _save(fig, "toss_decision.png")


# ── 4. Does winning the toss help win the match? ───────────────────────────────
def plot_toss_match_win(matches: pd.DataFrame):
    df = matches.copy()
    df["toss_match_win"] = df["toss_winner"] == df["winner"]
    summary = df["toss_match_win"].value_counts().rename({True: "Won Both", False: "Won Toss Only"})
    fig, ax = plt.subplots(figsize=(7, 5))
    summary.plot(kind="bar", ax=ax, color=["#2ecc71", "#e74c3c"], width=0.5, edgecolor="white")
    ax.set_title("Toss Winner Winning the Match", fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Matches")
    ax.set_xticklabels(summary.index, rotation=0)
    _save(fig, "toss_win_match_win.png")


# ── 5. Win type distribution ───────────────────────────────────────────────────
def plot_win_type(matches: pd.DataFrame):
    result_types = matches["result"].str.lower()
    type_map = {
        "runs": "Won by Runs",
        "wickets": "Won by Wickets",
        "tie": "Tie / No Result",
        "no result": "Tie / No Result",
    }
    mapped = result_types.map(lambda x: next((v for k, v in type_map.items() if k in str(x)), "Other"))
    counts = mapped.value_counts()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(counts, labels=counts.index, autopct="%1.1f%%",
           colors=["#3498db", "#e67e22", "#95a5a6"],
           wedgeprops={"edgecolor": "white", "linewidth": 2}, startangle=90)
    ax.set_title("Match Win Type Distribution", fontsize=14, fontweight="bold")
    _save(fig, "win_by_type.png")


# ── 6. Most successful teams ───────────────────────────────────────────────────
def plot_top_winners(matches: pd.DataFrame, top_n: int = 10):
    wins = matches["winner"].value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=(12, 5))
    wins.plot(kind="bar", ax=ax, color=ACCENT, edgecolor="white", width=0.7)
    ax.set_title(f"Top {top_n} Teams by Total IPL Wins", fontsize=14, fontweight="bold")
    ax.set_ylabel("Total Wins")
    plt.xticks(rotation=30, ha="right")
    _save(fig, "top_winners.png")


# ── 7. Total runs scored per season ───────────────────────────────────────────
def plot_runs_per_season(deliveries: pd.DataFrame, matches: pd.DataFrame):
    merged = deliveries.merge(matches[["id", "season"]], left_on="match_id", right_on="id")
    season_runs = merged.groupby("season")["total_runs"].sum()
    fig, ax = plt.subplots(figsize=(12, 5))
    season_runs.plot(kind="line", ax=ax, marker="o", color=ACCENT, linewidth=2.5)
    ax.fill_between(season_runs.index, season_runs.values, alpha=0.15, color=ACCENT)
    ax.set_title("Total Runs Scored per IPL Season", fontsize=14, fontweight="bold")
    ax.set_ylabel("Total Runs")
    ax.set_xlabel("Season")
    _save(fig, "runs_per_season.png")


# ── Main ───────────────────────────────────────────────────────────────────────
def run_eda(matches: pd.DataFrame, deliveries: pd.DataFrame):
    print("\n🔍  Running EDA & Visualizations …")
    plot_matches_per_season(matches)
    plot_top_venues(matches)
    plot_toss_decision(matches)
    plot_toss_match_win(matches)
    plot_win_type(matches)
    plot_top_winners(matches)
    plot_runs_per_season(deliveries, matches)
    print("✅  EDA complete — all charts saved to outputs/\n")


if __name__ == "__main__":
    matches, deliveries = load_data()
    run_eda(matches, deliveries)
