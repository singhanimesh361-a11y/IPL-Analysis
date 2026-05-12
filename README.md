# 🏏 IPL / Cricket Analysis Project

A comprehensive Python-based data analysis project covering player stats, team performance, points table, visualizations, and ML-based match prediction using the public IPL dataset.

---

## 📁 Project Structure

```
ipl_analysis/
├── data/                   ← Place your Kaggle CSV files here
│   ├── matches.csv
│   └── deliveries.csv
├── outputs/                ← All charts and plots saved here
├── models/                 ← Trained ML models saved here
├── 01_data_loader.py       ← Data loading & preprocessing
├── 02_eda_visualizations.py← EDA & charts
├── 03_player_analysis.py   ← Batting & bowling stats
├── 04_team_analysis.py     ← Team performance & H2H
├── 05_points_table.py      ← Season-wise points table
├── 06_ml_prediction.py     ← Match winner prediction ML model
├── run_all.py              ← Run the full pipeline at once
└── README.md
```

---

## 📦 Dataset

Download from Kaggle:  
👉 https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020

Place `matches.csv` and `deliveries.csv` inside the `data/` folder.

---

## ⚙️ Setup & Installation

```bash
# 1. Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline
python run_all.py

# OR run individual modules
python data_loader.py
python eda_visualizations.py
python player_analysis.py
python team_analysis.py
python points_table.py
python ml_prediction.py
```

---

## 🔍 Features

| Module | What it does |
|--------|-------------|
| `01_data_loader.py` | Loads, cleans, and merges datasets |
| `02_eda_visualizations.py` | Win by margin, toss impact, venue analysis, season trends |
| `03_player_analysis.py` | Top batsmen, bowlers, strike rate, economy, comparison |
| `04_team_analysis.py` | Win %, head-to-head records, home vs away |
| `05_points_table.py` | Generates points table for any IPL season |
| `06_ml_prediction.py` | Logistic Regression + Random Forest to predict match winner |

---

## 📊 Sample Outputs

- Bar charts, pie charts, heatmaps saved to `outputs/`
- Trained models saved to `models/`
- Points table printed as DataFrame

---

## 🛠️ Requirements

See `requirements.txt` for full list. Key libraries:
- `pandas`, `numpy` — data manipulation
- `matplotlib`, `seaborn` — visualizations
- `scikit-learn` — ML models
- `joblib` — model persistence
