import sys
import time

from data_loader import load_data


def _try_import(module_name: str):
    import importlib
    try:
        return importlib.import_module(module_name)
    except ImportError as e:
        print(f"⚠️ Could not import {module_name}: {e}")
        return None


def banner(title: str):
    print("\n" + "=" * 60)
    print(f"🏏 {title}")
    print("=" * 60)


def main():
    skip_ml = "--skip-ml" in sys.argv

    banner("IPL / Cricket Analysis Pipeline")
    start = time.time()

    matches, deliveries = load_data()

    eda_mod = _try_import("eda_visualizations")
    if eda_mod:
        eda_mod.run_eda(matches, deliveries)

    player_mod = _try_import("player_analysis")
    if player_mod:
        player_mod.run_player_analysis(matches, deliveries)

    team_mod = _try_import("team_analysis")
    if team_mod:
        team_mod.run_team_analysis(matches, deliveries)

    pt_mod = _try_import("points_table")
    if pt_mod:
        pt_mod.run_points_table(matches, deliveries)

    if not skip_ml:
        ml_mod = _try_import("ml_prediction")
        if ml_mod:
            ml_mod.run_ml_prediction(matches, deliveries)

    elapsed = time.time() - start

    banner(f"Pipeline Complete ({elapsed:.1f}s)")
    print("Charts saved in outputs/")
    print("Best model saved in models/")


if __name__ == "__main__":
    main()

