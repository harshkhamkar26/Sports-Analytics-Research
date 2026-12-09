# Pressure-Based IPL Performance Analytics Using Machine Learning

An end-to-end sports analytics and machine learning research project quantifying ball-by-ball **match-situation pressure (0–100)** in Indian Premier League (IPL) T20 cricket, predicting calibrated live **win probability**, evaluating **batter and bowler clutch repeatability**, discovering **K-Means player archetypes**, testing **pace-vs-spin matchups** and **dot-ball momentum**, and benchmarking cross-league generalization on **Australia's Big Bash League (BBL)**.

> **Important Scope Note:** The Pressure Index measures **observable match-situation pressure** from scoreboard state, remaining resources, prior venue par, and recent dot-ball squeeze—*not* a player's internal mental or physiological state.

---

## Key Verified Results (2008–2026 IPL, 1,243 Matches, 295,557 Deliveries)

- **Empirical Pressure Validation:** Moving from `Low` (`[0,25)`) to `Extreme` (`[75,100]`) pressure increases wickets per 100 legal balls from **4.17** to **9.67** (>2.3× risk), while dot-ball rate rises from **36.6%** to **42.6%**.
- **Weight Sensitivity:** Across 5 alternative weight schemes, High-Pressure player rankings remain highly robust (**Spearman $\rho = 0.878\text{–}0.959$** for batters; **$\rho = 0.930\text{–}0.967$** for bowlers).
- **Win Probability (Trained 2008–2022, Validated 2023, Held-Out Test 2024–2026):** Regularized **Logistic Regression** outperformed Random Forest and XGBoost on the modern high-scoring 2024–2026 test set (**Pooled Log Loss = 0.5179, Brier Score = 0.1755, ROC-AUC = 0.8155**; 2nd-innings **ROC-AUC = 0.9149**) because smooth log-odds generalize better across scoring-regime shifts than step-threshold trees.
- **Clutch Repeatability (Season $t$ vs $t+1$):** Baseline skill repeats strongly (Low-Pressure Bowler Economy $r=0.4987, p<0.0001$; Batter SR $r=0.3812, p=0.00001$), and High-Pressure Bowler Economy repeats moderately ($r=0.2784, p<0.0001$), whereas single-season Batter Clutch SR differential (`High - Low`) has weak year-over-year persistence ($r=0.1087, p=0.218$).
- **Dot-Ball Momentum Myth Check:** After controlling for identical match strata (`innings × phase × wickets_left × pressure_zone`), consecutive dot balls do *not* spike immediate next-ball wicket probability (`0` dots: **5.16%** vs `4+` dots: **4.57%**; adjusted Odds Ratio = **0.972**), instead reflecting a scoring freeze (`next_dot_pct` rises from **33.4%** to **48.5%**).
- **Cross-League Generalization (BBL, 662 Matches):** Zero-shot IPL models transfer cleanly to BBL (**Pooled Log Loss = 0.5270, Brier = 0.1797, ROC-AUC = 0.8044**).

---

## Project Structure

```text
├── app/                      # Phase 10: Streamlit simulator & interactive explorer
├── dashboard/                # Phase 9: Power BI star-schema CSVs, DAX, theme & 7-page guide
├── data/
│   ├── raw/                  # Cricsheet JSON archives (gitignored large files), people.csv, player_meta.csv
│   └── processed/            # Cleaned datasets, engineered features, model comparisons & summaries
├── models/                   # Saved joblib models (win_prob_inn1.joblib, win_prob_inn2.joblib)
├── notebooks/                # Walkthrough Jupyter notebook
├── reports/                  # Phase reports, data dictionary, paper draft, slides, viva Q&A, figures/
├── src/                      # Reproducible Python pipeline (phase2_data.py -> phase9_powerbi_export.py)
├── web/                      # Static interactive research showcase deployed on Vercel
├── progress.md               # Phase-by-phase resume tracker
└── requirements.txt          # Pinned Python dependencies
```

---

## Data Attribution & Licensing
- **Match Data & People Register:** [Cricsheet](https://cricsheet.org/) (`ipl_json.zip`, `bbl_json.zip`, `people.csv`), downloaded **2026-12-08**, licensed under **Open Data Commons Attribution License (ODC-By)**.
- **Bowling Style Metadata (Phase 8b):** `player_meta.csv` from [`mavaali/cricket-mcp`](https://github.com/mavaali/cricket-mcp) (compiled from ESPNCricinfo via `cricketdata`, matched via Cricsheet player IDs with **99.26%** IPL legal-ball coverage).

---

## Quick Start

```powershell
# 1. Activate environment (or install requirements)
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Run pipeline end-to-end
python src/phase2_data.py
python src/phase3_eda.py
python src/phase4_features.py
python src/phase5_pressure_index.py
python src/phase6_models.py
python src/phase7_players.py
python src/phase8_advanced.py
python src/phase9_powerbi_export.py

# 3. Launch Streamlit simulator
streamlit run app/streamlit_app.py
```

For the 7-page **Power BI Dashboard**, follow [dashboard/POWER_BI_BUILD_GUIDE.md](dashboard/POWER_BI_BUILD_GUIDE.md).
