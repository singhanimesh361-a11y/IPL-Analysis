"""
points_table.py
==================
Generates the IPL Points Table for any season (or all seasons).

Rules applied:
  Win  → 2 points
  Loss → 0 points
  Tie / No-Result → 1 point each

Output columns:
  Team | Played | Won | Lost | Tied/NR | Points | NRR (approx) | Position

Usage:
    python points_table.py              # prints all seasons
    python points_table.py 2023         # prints season 2023 only
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from data_loader import load_data  # type: ignore

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")


def _save(fig, name: str):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  💾  Saved → {path}")


# ── Core points table logic ────────────────────────────────────────────────────
def points_table(
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
    season: int | None = None,
) -> pd.DataFrame:
    """
    Compute the points table for a given season (or overall if season=None).
    """
    df = matches.copy()
    if season is not None:
        df = df[df["season"] == season]
    if df.empty:
        print(f"  ⚠️  No matches found for season {season}")
        return pd.DataFrame()

    # --- NRR helper: runs scored/against per over for each team per match ---
    # We use deliveries to compute actual runs & overs per innings
    def compute_nrr(df_m: pd.DataFrame, deliv: pd.DataFrame) -> dict:
        """Returns {team: nrr_float}"""
        season_ids = set(df_m["id"])
        d = deliv[deliv["match_id"].isin(season_ids)].copy()
        # runs per inning
        inn = d.groupby(["match_id", "inning", "batting_team"])["total_runs"].sum().reset_index()
        # balls bowled per inning (cap at 120 for 20-over games)
        balls = d.groupby(["match_id", "inning", "batting_team"])["ball"].count().reset_index()
        balls["overs"] = (balls["ball"] / 6).clip(upper=20)

        inn = inn.merge(balls[["match_id", "inning", "batting_team", "overs"]],
                        on=["match_id", "inning", "batting_team"])
        teams = pd.concat([df_m["team1"], df_m["team2"]]).unique()
        nrr_map = {}
        for team in teams:
            bat = inn[inn["batting_team"] == team]
            bowl = inn[inn["batting_team"] != team]
            # Filter to same match_ids
            bowl = bowl[bowl["match_id"].isin(bat["match_id"])]
            if bat.empty or bowl.empty or bat["overs"].sum() == 0 or bowl["overs"].sum() == 0:
                nrr_map[team] = 0.0
                continue
            rpo_scored = bat["total_runs"].sum() / bat["overs"].sum()
            rpo_conceded = bowl["total_runs"].sum() / bowl["overs"].sum()
            nrr_map[team] = round(rpo_scored - rpo_conceded, 3)
        return nrr_map

    # --- Build table row by row ---
    teams = pd.concat([df["team1"], df["team2"]]).unique()
    records = {t: {"played": 0, "won": 0, "lost": 0, "tied_nr": 0, "points": 0}
               for t in teams}

    for _, row in df.iterrows():
        t1, t2 = row["team1"], row["team2"]
        winner = row.get("winner", np.nan)
        result = str(row.get("result", "")).lower()

        records[t1]["played"] += 1
        records[t2]["played"] += 1

        if pd.isna(winner) or result in ("tie", "no result", "nan"):
            records[t1]["tied_nr"] += 1
            records[t2]["tied_nr"] += 1
            records[t1]["points"] += 1
            records[t2]["points"] += 1
        elif winner == t1:
            records[t1]["won"] += 1
            records[t1]["points"] += 2
            records[t2]["lost"] += 1
        elif winner == t2:
            records[t2]["won"] += 1
            records[t2]["points"] += 2
            records[t1]["lost"] += 1

    table = pd.DataFrame(records).T.reset_index().rename(columns={"index": "Team"})
    table = table.astype({"played": int, "won": int, "lost": int,
                          "tied_nr": int, "points": int})

    # NRR
    nrr = compute_nrr(df, deliveries)
    table["NRR"] = table["Team"].map(nrr).fillna(0.0)

    table = table.sort_values(["points", "NRR"], ascending=False).reset_index(drop=True)
    table.index += 1
    table.index.name = "Pos"
    table.columns = ["Team", "Played", "Won", "Lost", "Tied/NR", "Points", "NRR"]
    return table


# ── Plot points table ─────────────────────────────────────────────────────────
def plot_points_table(pt: pd.DataFrame, season: int | None = None):
    if pt.empty:
        return
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#f39c12" if i < 4 else "#3498db" for i in range(len(pt))]  # top 4 gold
    bars = ax.barh(pt["Team"], pt["Points"], color=colors)
    ax.bar_label(bars, padding=4, fontsize=9)
    ax.invert_yaxis()
    title = f"IPL Points Table – {season}" if season else "IPL Points Table (All-time)"
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Points")
    fig.text(0.01, 0.01, "🟡 Top 4 playoff spots", fontsize=8, color="#f39c12")
    safe = str(season) if season else "overall"
    _save(fig, f"points_table_{safe}.png")


# ── Main ──────────────────────────────────────────────────────────────────────
def run_points_table(matches: pd.DataFrame, deliveries: pd.DataFrame):
    print("\n📋  Generating Points Tables …")

    # Most recent season
    latest = int(matches["season"].max())
    pt = points_table(matches, deliveries, season=latest)
    print(f"\n🏆  IPL {latest} Points Table:")
    print(pt.to_string())
    plot_points_table(pt, season=latest)

    # All seasons summary
    all_seasons = sorted(matches["season"].dropna().unique().astype(int))
    for s in all_seasons[-3:]:  # last 3 seasons
        pt_s = points_table(matches, deliveries, season=s)
        if not pt_s.empty:
            plot_points_table(pt_s, season=s)
            print(f"\n  ✅  Season {s} table plotted.")

    print("✅  Points table generation complete!\n")
    return pt


if __name__ == "__main__":
    matches, deliveries = load_data()
    if len(sys.argv) > 1:
        try:
            yr = int(sys.argv[1])
        except ValueError:
            print("Usage: python points_table.py [YEAR]")
            sys.exit(1)
        pt = points_table(matches, deliveries, season=yr)
        print(f"\n🏆  IPL {yr} Points Table:")
        print(pt.to_string())
        plot_points_table(pt, season=yr)
    else:
        run_points_table(matches, deliveries)
