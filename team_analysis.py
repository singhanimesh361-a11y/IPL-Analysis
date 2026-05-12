"""
team_analysis.py
===================
Team-level performance analysis.

Functions:
  - team_win_rate()          → Win % for all teams (overall & per season)
  - head_to_head()           → H2H record between two teams
  - team_season_performance()→ Season-wise wins for one team
  - home_away_performance()  → Win rate at home venue vs away
  - plot_team_heatmap()      → Win-count heatmap across seasons

Usage:
    python team_analysis.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from data_loader import load_data  # type: ignore

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")
ACCENT = "#E8542A"


def _save(fig, name: str):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  💾  Saved → {path}")


# ── Overall win rate ───────────────────────────────────────────────────────────
def team_win_rate(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Returns DataFrame with: team, played, wins, win_pct
    """
    teams = pd.concat([matches["team1"], matches["team2"]]).value_counts().rename("played")
    wins = matches["winner"].value_counts().rename("wins")
    df = pd.DataFrame({"played": teams, "wins": wins}).dropna()
    df["win_pct"] = (df["wins"] / df["played"] * 100).round(1)
    df = df.sort_values("win_pct", ascending=False).reset_index()
    df.columns = ["team", "played", "wins", "win_pct"]
    return df


def plot_win_rate(matches: pd.DataFrame):
    df = team_win_rate(matches).head(12)
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(df["team"], df["win_pct"], color=ACCENT)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)
    ax.set_title("IPL Team Win Percentage (All Time)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Win %")
    ax.invert_yaxis()
    _save(fig, "team_win_rate.png")


# ── Head-to-Head ───────────────────────────────────────────────────────────────
def head_to_head(matches: pd.DataFrame, team1: str, team2: str) -> pd.DataFrame:
    """
    Returns H2H DataFrame for team1 vs team2.
    """
    mask = (
        ((matches["team1"] == team1) & (matches["team2"] == team2)) |
        ((matches["team1"] == team2) & (matches["team2"] == team1))
    )
    h2h = matches[mask].copy()
    if h2h.empty:
        print(f"  ⚠️  No H2H matches found between {team1!r} and {team2!r}")
        return pd.DataFrame()

    t1_wins = (h2h["winner"] == team1).sum()
    t2_wins = (h2h["winner"] == team2).sum()
    total = len(h2h)
    print(f"\n  🏏  {team1} vs {team2}")
    print(f"     Total matches : {total}")
    print(f"     {team1:30s}: {t1_wins} wins  ({t1_wins/total*100:.1f}%)")
    print(f"     {team2:30s}: {t2_wins} wins  ({t2_wins/total*100:.1f}%)")

    return h2h[["season", "date", "venue", "toss_winner",
                "toss_decision", "winner", "result", "result_margin"]]


def plot_h2h(matches: pd.DataFrame, team1: str, team2: str):
    mask = (
        ((matches["team1"] == team1) & (matches["team2"] == team2)) |
        ((matches["team1"] == team2) & (matches["team2"] == team1))
    )
    h2h = matches[mask]
    if h2h.empty:
        return

    wins = {
        team1: (h2h["winner"] == team1).sum(),
        team2: (h2h["winner"] == team2).sum(),
        "No Result": h2h["winner"].isna().sum(),
    }
    wins = {k: v for k, v in wins.items() if v > 0}
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie(wins.values(), labels=wins.keys(), autopct="%1.0f%%",
           colors=["#3498db", "#e74c3c", "#95a5a6"],
           wedgeprops={"edgecolor": "white", "linewidth": 2})
    ax.set_title(f"H2H: {team1} vs {team2}", fontsize=13, fontweight="bold")
    _save(fig, f"h2h_{team1.replace(' ','_')}_vs_{team2.replace(' ','_')}.png")


# ── Season-wise performance ────────────────────────────────────────────────────
def team_season_performance(matches: pd.DataFrame, team: str) -> pd.DataFrame:
    team_matches = matches[(matches["team1"] == team) | (matches["team2"] == team)]
    seasons = team_matches.groupby("season").apply(
        lambda g: pd.Series({
            "played": len(g),
            "wins": (g["winner"] == team).sum(),
            "win_pct": round((g["winner"] == team).sum() / len(g) * 100, 1),
        })
    ).reset_index()
    return seasons


def plot_team_season(matches: pd.DataFrame, team: str):
    df = team_season_performance(matches, team)
    if df.empty:
        print(f"  ⚠️  Team {team!r} not found.")
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["season"], df["wins"], marker="o", color=ACCENT, linewidth=2.5, label="Wins")
    ax.fill_between(df["season"], df["wins"], alpha=0.15, color=ACCENT)
    ax.set_title(f"{team} – Season-wise Wins", fontsize=14, fontweight="bold")
    ax.set_ylabel("Wins")
    ax.set_xlabel("Season")
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    safe_name = team.replace(" ", "_").replace("/", "_")
    _save(fig, f"team_season_{safe_name}.png")


# ── Season heatmap (all teams) ─────────────────────────────────────────────────
def plot_team_heatmap(matches: pd.DataFrame):
    pivot = (
        matches.groupby(["winner", "season"])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )
    # Keep only teams with at least one win
    pivot = pivot[pivot.sum(axis=1) > 0]

    fig, ax = plt.subplots(figsize=(16, 8))
    sns.heatmap(
        pivot, annot=True, fmt="d", cmap="YlOrRd",
        linewidths=0.5, ax=ax, cbar_kws={"label": "Wins"}
    )
    ax.set_title("IPL Wins by Team & Season (Heatmap)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Season")
    ax.set_ylabel("Team")
    plt.tight_layout()
    _save(fig, "team_season_heatmap.png")


# ── Home vs Away ───────────────────────────────────────────────────────────────
def home_away_performance(matches: pd.DataFrame) -> pd.DataFrame:
    """
    A rough proxy: if the team name appears in the venue name → home match.
    """
    results = []
    all_teams = pd.concat([matches["team1"], matches["team2"]]).unique()
    for team in all_teams:
        team_matches = matches[(matches["team1"] == team) | (matches["team2"] == team)]
        team_key = team.split()[-1].lower()  # e.g. "mumbai" from "Mumbai Indians"
        home_mask = team_matches["venue"].str.lower().str.contains(team_key, na=False)
        home = team_matches[home_mask]
        away = team_matches[~home_mask]
        if home.empty and away.empty:
            continue
        results.append({
            "team": team,
            "home_played": len(home),
            "home_wins": (home["winner"] == team).sum(),
            "home_win_pct": round((home["winner"] == team).sum() / max(len(home), 1) * 100, 1),
            "away_played": len(away),
            "away_wins": (away["winner"] == team).sum(),
            "away_win_pct": round((away["winner"] == team).sum() / max(len(away), 1) * 100, 1),
        })
    return pd.DataFrame(results).sort_values("home_win_pct", ascending=False)


# ── Main ──────────────────────────────────────────────────────────────────────
def run_team_analysis(matches: pd.DataFrame, deliveries: pd.DataFrame):
    print("\n📊  Running Team Analysis …")

    print("\n🏆  Overall Team Win Rates:")
    print(team_win_rate(matches).to_string(index=False))
    plot_win_rate(matches)

    # Head-to-head example: CSK vs MI
    team_a = "Chennai Super Kings"
    team_b = "Mumbai Indians"
    head_to_head(matches, team_a, team_b)
    plot_h2h(matches, team_a, team_b)

    # Season trend for MI
    plot_team_season(matches, team_b)

    # Full heatmap
    plot_team_heatmap(matches)

    print("✅  Team analysis complete!\n")


if __name__ == "__main__":
    matches, deliveries = load_data()
    run_team_analysis(matches, deliveries)
