"""
player_analysis.py
=====================
Player-level batting and bowling statistics, comparisons, and charts.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from data_loader import load_data

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
ACCENT = "#E8542A"


def _save(fig, name: str):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"💾 Saved → {path}")


# ── Batting scorecard ─────────────────────────────────────────────────────────
def batting_scorecard(deliveries: pd.DataFrame, top_n: int = 20):

    bat = deliveries.copy()

    agg = (
        bat.groupby("batter")
        .agg(
            runs=("batsman_runs", "sum"),
            balls=("ball", "count"),
        )
        .reset_index()
    )

    innings = (
        bat.groupby(["match_id", "inning", "batter"])
        .agg(inn_runs=("batsman_runs", "sum"))
        .reset_index()
    )

    innings_count = innings.groupby("batter").size().rename("innings")

    dismissals = (
        bat[bat["player_dismissed"] == bat["batter"]]
        .groupby("batter")
        .size()
        .rename("outs")
    )

    scores = innings.groupby("batter")["inn_runs"].apply(list)

    def count_50s(lst):
        return sum(50 <= x < 100 for x in lst)

    def count_100s(lst):
        return sum(x >= 100 for x in lst)

    def highest(lst):
        return max(lst) if lst else 0

    agg = agg.join(innings_count, on="batter")
    agg = agg.join(dismissals, on="batter")

    agg["outs"] = agg["outs"].fillna(0).astype(int)

    agg["average"] = (
        agg["runs"] / agg["outs"].replace(0, np.nan)
    ).round(2)

    agg["strike_rate"] = (
        (agg["runs"] / agg["balls"]) * 100
    ).round(2)

    agg["50s"] = agg["batter"].map(scores.apply(count_50s))
    agg["100s"] = agg["batter"].map(scores.apply(count_100s))
    agg["highest_score"] = agg["batter"].map(scores.apply(highest))

    top = agg.nlargest(top_n, "runs").reset_index(drop=True)
    top.index += 1

    return top[
        [
            "batter",
            "innings",
            "runs",
            "balls",
            "average",
            "strike_rate",
            "50s",
            "100s",
            "highest_score",
        ]
    ]


# ── Bowling scorecard ─────────────────────────────────────────────────────────
def bowling_scorecard(deliveries: pd.DataFrame, top_n: int = 20):

    bow = deliveries.copy()

    wickets_df = bow[
        bow["dismissal_kind"].notna()
        & (~bow["dismissal_kind"].isin(
            ["run out", "retired hurt", "obstructing the field"]
        ))
    ]

    wkts = wickets_df.groupby("bowler").size().rename("wickets")

    agg = (
        bow.groupby("bowler")
        .agg(
            runs_conceded=("total_runs", "sum"),
            balls=("ball", "count"),
        )
        .reset_index()
    )

    agg = agg.join(wkts, on="bowler")

    agg["wickets"] = agg["wickets"].fillna(0).astype(int)

    agg["overs"] = (agg["balls"] / 6).round(1)

    agg["economy"] = (
        agg["runs_conceded"] / agg["overs"].replace(0, np.nan)
    ).round(2)

    agg["bowling_average"] = (
        agg["runs_conceded"] / agg["wickets"].replace(0, np.nan)
    ).round(2)

    match_wkts = (
        wickets_df.groupby(["match_id", "bowler"])
        .size()
        .reset_index(name="match_wickets")
    )

    match_runs = (
        bow.groupby(["match_id", "bowler"])["total_runs"]
        .sum()
        .reset_index(name="match_runs")
    )

    best = match_wkts.merge(match_runs, on=["match_id", "bowler"])

    best["figures"] = (
        best["match_wickets"].astype(str)
        + "/"
        + best["match_runs"].astype(str)
    )

    best = best.sort_values(
        ["match_wickets", "match_runs"],
        ascending=[False, True]
    )

    best_fig = best.groupby("bowler")["figures"].first().rename("best_figures")

    agg = agg.join(best_fig, on="bowler")

    top = agg.nlargest(top_n, "wickets").reset_index(drop=True)
    top.index += 1

    return top[
        [
            "bowler",
            "wickets",
            "runs_conceded",
            "overs",
            "economy",
            "bowling_average",
            "best_figures",
        ]
    ]


# ── Six & Four leaders ────────────────────────────────────────────────────────
def six_four_leaders(deliveries: pd.DataFrame, top_n: int = 10):

    sixes = (
        deliveries[deliveries["batsman_runs"] == 6]
        .groupby("batter")
        .size()
        .nlargest(top_n)
        .rename("sixes")
    )

    fours = (
        deliveries[deliveries["batsman_runs"] == 4]
        .groupby("batter")
        .size()
        .nlargest(top_n)
        .rename("fours")
    )

    return sixes.reset_index(), fours.reset_index()


# ── Compare batsmen ───────────────────────────────────────────────────────────
def compare_batsmen(
    deliveries: pd.DataFrame,
    players: list[str],
    save: bool = True,
):

    stats = []

    for p in players:

        d = deliveries[deliveries["batter"] == p]

        if d.empty:
            continue

        outs = (
            deliveries[deliveries["player_dismissed"] == p].shape[0]
        ) or 1

        stats.append({
            "Player": p,
            "Total Runs": d["batsman_runs"].sum(),
            "Strike Rate": round(
                d["batsman_runs"].sum() / len(d) * 100, 2
            ),
            "Average": round(
                d["batsman_runs"].sum() / outs, 2
            ),
        })

    if not stats:
        return

    df = pd.DataFrame(stats).set_index("Player")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    colors = sns.color_palette("tab10", len(stats))

    for i, col in enumerate(
        ["Total Runs", "Strike Rate", "Average"]
    ):

        df[col].plot(
            kind="bar",
            ax=axes[i],
            color=colors,
            edgecolor="white",
        )

        axes[i].set_title(col)
        axes[i].tick_params(axis="x", rotation=20)

    fig.suptitle("Batsman Comparison")

    plt.tight_layout()

    if save:
        _save(fig, "compare_batsmen.png")
    else:
        plt.show()


# ── Compare bowlers ───────────────────────────────────────────────────────────
def compare_bowlers(
    deliveries: pd.DataFrame,
    players: list[str],
    save: bool = True,
):

    stats = []

    for p in players:

        d = deliveries[deliveries["bowler"] == p]

        if d.empty:
            continue

        wkts_df = d[
            d["dismissal_kind"].notna()
            & (~d["dismissal_kind"].isin(
                ["run out", "retired hurt", "obstructing the field"]
            ))
        ]

        overs = len(d) / 6 or 1
        wkts = len(wkts_df) or 1

        stats.append({
            "Player": p,
            "Wickets": len(wkts_df),
            "Economy": round(d["total_runs"].sum() / overs, 2),
            "Bowling Avg": round(d["total_runs"].sum() / wkts, 2),
        })

    if not stats:
        return

    df = pd.DataFrame(stats).set_index("Player")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    colors = sns.color_palette("tab10", len(stats))

    for i, col in enumerate(
        ["Wickets", "Economy", "Bowling Avg"]
    ):

        df[col].plot(
            kind="bar",
            ax=axes[i],
            color=colors,
            edgecolor="white",
        )

        axes[i].set_title(col)
        axes[i].tick_params(axis="x", rotation=20)

    fig.suptitle("Bowler Comparison")

    plt.tight_layout()

    if save:
        _save(fig, "compare_bowlers.png")
    else:
        plt.show()


# ── Main ──────────────────────────────────────────────────────────────────────
def run_player_analysis(matches, deliveries):

    print("\n🏏 Running Player Analysis …")

    print("\n📊 Top 10 Batters:")

    bat_sc = batting_scorecard(deliveries, top_n=10)

    print(bat_sc.to_string())

    print("\n⚾ Top 10 Bowlers:")

    bow_sc = bowling_scorecard(deliveries, top_n=10)

    print(bow_sc.to_string())

    sixes, fours = six_four_leaders(deliveries)

    print("\n💥 Six Leaders:\n", sixes.to_string(index=False))

    print("\n4️⃣ Four Leaders:\n", fours.to_string(index=False))

    top_bat_players = bat_sc["batter"].head(5).tolist()

    compare_batsmen(deliveries, top_bat_players)

    top_bow_players = bow_sc["bowler"].head(5).tolist()

    compare_bowlers(deliveries, top_bow_players)

    print("✅ Player analysis complete!\n")

    return bat_sc, bow_sc


if __name__ == "__main__":

    matches, deliveries = load_data()

    run_player_analysis(matches, deliveries)