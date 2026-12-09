# End-to-End Technical Project Report
## Pressure-Based IPL Performance Analytics Using Machine Learning

**Prepared by:** Student & Senior Data Scientist Mentor  
**Data Cutoff & Download Date:** 2026-12-08 (Cricsheet IPL 2008–2026, ODC-By; BBL, ODC-By)

---

## 1. Executive Summary
This project builds an end-to-end, leakage-free analytics framework to quantify **situational match pressure (0–100)** on every IPL delivery, predict calibrated **win probability**, and evaluate **player clutch performance, stability, archetypes, matchups, and momentum**. Across **1,243 IPL matches (295,557 regular deliveries, 175 super-over deliveries)** spanning 19 seasons (2008–2026), we demonstrate that:
1. Situational pressure strongly separates match risk: empirical wicket rates more than double from **4.17 per 100 balls** (`Low`) to **9.67 per 100 balls** (`Extreme`).
2. Under strict temporal validation (trained on 2008–2022, validated on 2023, tested on 2024–2026), **Logistic Regression** achieves the best held-out calibration and probability accuracy (**Pooled Log Loss = 0.5179, Brier = 0.1755, ROC-AUC = 0.8155**), outperforming Random Forest (`0.5434`) and XGBoost (`0.5433`) when scoring environments shift upward in 2024–2026.
3. Bowler high-pressure economy shows statistically significant year-over-year repeatability ($r = 0.2784, p < 0.0001$), whereas batter single-season clutch strike-rate uplift (`High - Low`) is largely noisy ($r = 0.1087, p = 0.218$).

---

## 2. Pipeline Architecture & Phase Summary

### Phase 1–2: Planning, Acquisition & Cleaning
- Reviewed Shah & Shah (2014), Bhattacharjee & Lemmer (2016), Bhattacharjee & Talukdar (2019), Bandyopadhyay & Bhattacharjee, and ML win-probability literature.
- Standardized 4 renamed IPL franchises (`Delhi Daredevils` → `Delhi Capitals`, `Kings XI Punjab` → `Punjab Kings`, `Royal Challengers Bangalore` → `Royal Challengers Bengaluru`, `Rising Pune Supergiants` → `Rising Pune Supergiant`) and renamed stadiums (`Feroz Shah Kotla`, `Motera`, `Mohali`, `Chinnaswamy`, `Subrata Roy Sahara`).
- Resolved 3 player-name aliases via Cricsheet `people.csv` IDs (`NA Saini`/`Navdeep Saini`, `Arshad Khan`/`Arshad Khan (2)`, `S Arora`/`Salil Arora`).
- Separated **34 super-over innings** (16 tied matches) into `ipl_super_overs.csv`, preserved **23 DLS matches** using exact cricket overs-to-balls conversion (e.g., `9.2` overs = 56 balls), and logged 4 historical 7-legal-ball overs faithfully.

### Phase 3: Exploratory Data Analysis
- **Scoring by Phase (1st vs 2nd innings):** Powerplay `7.95` vs `8.23` RPO; Middle `7.93` vs `7.97` RPO; Death `10.34` vs `9.70` RPO.
- **Season Evolution:** Avg 1st-innings non-DLS score climbed from **150.34** (2009, RR 7.48) to **195.70** (2026, RR 9.88).
- **Venue Extremes (>=15 non-DLS matches):** Highest avg 1st-innings score at `Narendra Modi Stadium, Ahmedabad` (**179.82**); lowest at `Sheikh Zayed Stadium, Abu Dhabi` (**158.97**, chase win 60.0%).

### Phase 4–5: Zero-Leakage Features & 0–100 Pressure Index
- Engineered 91 columns strictly from pre-delivery state (`runs_so_far`, `wickets_left`, `balls_left`, `crr`, `rrr`, `rrr_minus_crr`, `consec_dot_balls`, `dots_last_12`, `partnership_runs/balls`), **expanding empirical-Bayes prior venue par** (strictly pre-match date), and **rolling 10-match prior player form**.
- Built dual-innings Pressure Index (`0–100`) labeled `Low` `[0,25)`, `Medium` `[25,50)`, `High` `[50,75)`, `Extreme` `[75,100]`.
- Verified robustness across 5 weight perturbations (`Spearman ρ = 0.878–0.959` batters, `0.930–0.967` bowlers).

### Phase 6: Win Probability & Calibration
- **Innings 1 Test (2024–2026):** Logistic Regression (`LogLoss 0.6402, AUC 0.7137`) vs XGBoost (`0.6553, 0.7051`) vs Random Forest (`0.6563, 0.7074`).
- **Innings 2 Test (2024–2026):** Logistic Regression (`LogLoss 0.3855, Brier 0.1242, AUC 0.9149`) vs Random Forest (`0.4211, 0.9059`) vs XGBoost (`0.4220, 0.9094`).
- Top drivers: `crr`, `pressure_index`, `balls_left`, `wickets_left` in Innings 1; `rrr`, `rrr_minus_crr`, `runs_left`, `runs_so_far` in Innings 2.

### Phase 7–8: Players, Clusters, Matchups, Momentum, Turning Points & BBL
- **Clutch Leaders (min 150 Low & 150 High balls):** Top Batters include `Tilak Varma` (High SR 189.96, Stability 92.84), `AB de Villiers` (High SR 187.74), `MA Agarwal`, `KS Williamson`, `CH Gayle`; Top Bowlers by Clutch Score include `S Nadeem` (High Econ 5.72), `Harshit Rana` (7.68 vs 10.06 Low), `S Sreesanth`, `CV Varun`.
- **K-Means ($k=4$) Archetypes:** Batters (`Clutch Accelerators`, `Crisis Anchors`, `Steady Accumulators`, `Low-Pressure Front-Runners`); Bowlers (`Pressure Containers`, `Clutch Improvers`, `Pressure Strike Bowlers`, `High-Variance / Exposed`).
- **Pace vs Spin:** Under high pressure, batter SR drops sharply against Spin (`127.50` → `121.25`, dot% `34.0%` → `38.5%`) whereas against Pace SR holds (`136.92` → `137.40`) while average drops (`29.86` → `18.36`).
- **Momentum:** Matched-situation wicket probability slightly decreases across dot streaks (`5.16%` at 0 dots to `4.57%` at 4+ dots; adjusted OR = `0.972`), showing dot streaks signal batting caution/containment rather than immediate dismissal spikes.
- **BBL Generalization (662 matches, 153,205 balls):** Zero-shot IPL models achieve **Pooled LogLoss = 0.5270, Brier = 0.1797, ROC-AUC = 0.8044**, confirming cross-league portability despite BBL's lower overall run rate (`8.14` vs IPL `8.47`).

### Phase 9–10: Power BI & Streamlit
- Exported 8 star-schema CSVs, DAX measures, JSON theme, and 7-page guide in `dashboard/`.
- Built and verified interactive Streamlit simulator in `app/streamlit_app.py`.
