"""
ml_prediction.py
===================
Predicts the winner of an IPL match using:
  - Logistic Regression
  - Random Forest Classifier

Features engineered:
  - Team historical win rates
  - Toss winner advantage
  - Toss decision (bat/field)
  - Venue win rates per team
  - Season number

Usage:
    python ml_prediction.py              # trains & evaluates
    python ml_prediction.py predict      # interactive prediction
"""

import os
import sys
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib

warnings.filterwarnings("ignore")

from data_loader import load_data  # type: ignore

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")


def _save(fig, name: str):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  💾  Saved → {path}")


# ── Feature engineering ────────────────────────────────────────────────────────
def engineer_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Build ML-ready feature matrix from matches DataFrame."""
    df = matches.copy()

    # Drop matches with no winner
    df = df[df["winner"].notna()].reset_index(drop=True)

    # ── Historical win rate per team ──────────────────────────────────────────
    # Compute running win rate at the time of each match (avoid leakage)
    all_teams = pd.concat([df["team1"], df["team2"]]).unique()
    win_counts = {t: 0 for t in all_teams}
    match_counts = {t: 0 for t in all_teams}

    t1_winrate, t2_winrate = [], []
    for _, row in df.iterrows():
        t1, t2 = row["team1"], row["team2"]
        wr1 = win_counts[t1] / match_counts[t1] if match_counts[t1] > 0 else 0.5
        wr2 = win_counts[t2] / match_counts[t2] if match_counts[t2] > 0 else 0.5
        t1_winrate.append(wr1)
        t2_winrate.append(wr2)
        # Update after recording
        match_counts[t1] += 1
        match_counts[t2] += 1
        if row["winner"] == t1:
            win_counts[t1] += 1
        elif row["winner"] == t2:
            win_counts[t2] += 1

    df["t1_hist_winrate"] = t1_winrate
    df["t2_hist_winrate"] = t2_winrate
    df["winrate_diff"] = df["t1_hist_winrate"] - df["t2_hist_winrate"]

    # ── Toss features ─────────────────────────────────────────────────────────
    df["toss_winner_is_team1"] = (df["toss_winner"] == df["team1"]).astype(int)
    df["toss_bat"] = (df["toss_decision"] == "bat").astype(int)

    # ── Venue win rate for team1 ───────────────────────────────────────────────
    venue_wins = (
        df.groupby(["venue", "winner"])
        .size()
        .unstack(fill_value=0)
    )
    # For each match: proportion of times team1 has won at this venue
    def get_venue_wr(row):
        try:
            v = row["venue"]
            t1 = row["team1"]
            if v not in venue_wins.index or t1 not in venue_wins.columns:
                return 0.5
            wins_here = venue_wins.loc[v, t1]
            total_here = venue_wins.loc[v].sum()
            return wins_here / total_here if total_here > 0 else 0.5
        except Exception:
            return 0.5

    df["venue_t1_winrate"] = df.apply(get_venue_wr, axis=1)

    # ── Season as numeric feature ─────────────────────────────────────────────
    df["season_num"] = df["season"].astype(float)

    # ── Target variable: 1 if team1 wins, 0 if team2 wins ────────────────────
    df["target"] = (df["winner"] == df["team1"]).astype(int)

    feature_cols = [
        "t1_hist_winrate", "t2_hist_winrate", "winrate_diff",
        "toss_winner_is_team1", "toss_bat",
        "venue_t1_winrate", "season_num",
    ]
    return df[feature_cols + ["target", "team1", "team2", "winner", "venue", "season"]]


# ── Train & evaluate ───────────────────────────────────────────────────────────
def train_models(df: pd.DataFrame):
    feature_cols = [
        "t1_hist_winrate", "t2_hist_winrate", "winrate_diff",
        "toss_winner_is_team1", "toss_bat",
        "venue_t1_winrate", "season_num",
    ]
    X = df[feature_cols]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=6, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.1, max_depth=4, random_state=42
        ),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        cv = cross_val_score(model, X, y, cv=5, scoring="accuracy")
        results[name] = {
            "model": model, "accuracy": acc,
            "cv_mean": cv.mean(), "cv_std": cv.std(), "preds": preds,
        }
        print(f"\n  📌  {name}")
        print(f"     Test Accuracy : {acc:.4f} ({acc*100:.1f}%)")
        print(f"     CV Accuracy   : {cv.mean():.4f} ± {cv.std():.4f}")
        print()
        print(classification_report(y_test, preds, target_names=["Team2 wins", "Team1 wins"]))

    return results, X_test, y_test, feature_cols


def plot_confusion_matrices(results: dict, y_test):
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    if len(results) == 1:
        axes = [axes]
    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, res["preds"])
        disp = ConfusionMatrixDisplay(cm, display_labels=["Team2 Wins", "Team1 Wins"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name, fontweight="bold")
    fig.suptitle("Confusion Matrices", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _save(fig, "confusion_matrices.png")


def plot_feature_importance(results: dict, feature_cols: list):
    rf = results.get("Random Forest")
    if rf is None:
        return
    importances = rf["model"].feature_importances_
    feat_df = (
        pd.DataFrame({"feature": feature_cols, "importance": importances})
        .sort_values("importance", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(feat_df["feature"], feat_df["importance"], color="#3498db")
    ax.set_title("Feature Importance (Random Forest)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance")
    _save(fig, "feature_importance.png")


def plot_model_comparison(results: dict):
    names = list(results.keys())
    accs = [results[n]["accuracy"] for n in names]
    cvs = [results[n]["cv_mean"] for n in names]

    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width / 2, accs, width, label="Test Accuracy", color="#E8542A")
    bars2 = ax.bar(x + width / 2, cvs, width, label="CV Accuracy (mean)", color="#1C3F6E")
    ax.bar_label(bars1, fmt="%.3f", padding=3, fontsize=9)
    ax.bar_label(bars2, fmt="%.3f", padding=3, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Comparison – Accuracy", fontsize=14, fontweight="bold")
    ax.legend()
    _save(fig, "model_comparison.png")


def save_best_model(results: dict, feature_cols: list):
    best_name = max(results, key=lambda n: results[n]["cv_mean"])
    best = results[best_name]["model"]
    path = os.path.join(MODEL_DIR, "best_model.pkl")
    joblib.dump({"model": best, "features": feature_cols, "name": best_name}, path)
    print(f"\n  💾  Best model ({best_name}) saved → {path}")
    return best_name, best


# ── Interactive prediction ─────────────────────────────────────────────────────
def predict_winner(model_path: str | None = None):
    """Load saved model and make a prediction for user-provided input."""
    if model_path is None:
        model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    if not os.path.exists(model_path):
        print("  ⚠️  No saved model found. Run training first.")
        return

    payload = joblib.load(model_path)
    model = payload["model"]
    feat = payload["features"]
    print(f"\n  🤖  Using model: {payload['name']}")
    print("  Enter match details (press Enter to use default):\n")

    try:
        t1_wr = float(input("  Team 1 historical win rate (0.0–1.0) [0.5]: ") or 0.5)
        t2_wr = float(input("  Team 2 historical win rate (0.0–1.0) [0.5]: ") or 0.5)
        toss_t1 = int(input("  Did Team 1 win the toss? (1=yes, 0=no) [1]: ") or 1)
        toss_bat = int(input("  Toss decision: bat? (1=bat, 0=field) [1]: ") or 1)
        venue_wr = float(input("  Team 1 venue win rate (0.0–1.0) [0.5]: ") or 0.5)
        season = float(input("  Season year e.g. 2023 [2023]: ") or 2023)
    except (ValueError, EOFError):
        print("  ⚠️  Invalid input, using defaults.")
        t1_wr, t2_wr, toss_t1, toss_bat, venue_wr, season = 0.5, 0.5, 1, 1, 0.5, 2023

    X_input = pd.DataFrame([{
        "t1_hist_winrate": t1_wr,
        "t2_hist_winrate": t2_wr,
        "winrate_diff": t1_wr - t2_wr,
        "toss_winner_is_team1": toss_t1,
        "toss_bat": toss_bat,
        "venue_t1_winrate": venue_wr,
        "season_num": season,
    }])[feat]

    prob = model.predict_proba(X_input)[0]
    prediction = model.predict(X_input)[0]
    winner_label = "Team 1" if prediction == 1 else "Team 2"
    print(f"\n  🏆  Predicted Winner : {winner_label}")
    print(f"     Team 1 win prob  : {prob[1]*100:.1f}%")
    print(f"     Team 2 win prob  : {prob[0]*100:.1f}%\n")


# ── Main ──────────────────────────────────────────────────────────────────────
def run_ml_prediction(matches: pd.DataFrame, deliveries: pd.DataFrame):
    print("\n🤖  Running ML Match Prediction …")
    df = engineer_features(matches)
    print(f"  Feature matrix: {df.shape[0]} matches × {7} features")

    results, X_test, y_test, feature_cols = train_models(df)
    plot_confusion_matrices(results, y_test)
    plot_feature_importance(results, feature_cols)
    plot_model_comparison(results)
    best_name, _ = save_best_model(results, feature_cols)
    print(f"\n✅  ML training complete! Best model: {best_name}\n")
    return results


if __name__ == "__main__":
    matches, deliveries = load_data()
    if len(sys.argv) > 1 and sys.argv[1] == "predict":
        predict_winner()
    else:
        run_ml_prediction(matches, deliveries)
