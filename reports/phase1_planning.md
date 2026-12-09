# Phase 1: Planning — Pressure-Based IPL Performance Analytics Using Machine Learning

**Date:** 2026-12-08  
**Project Lead:** Student & Senior Data Scientist Mentor  
**Primary Data Source:** Cricsheet IPL ball-by-ball data (ODC-By license; XML under CC-BY 4.0; People/Venue registers under ODC-By)

---

## 1. Literature Review: Existing Cricket Pressure Index Research

Traditional cricket metrics—batting average, strike rate, bowling average, and economy rate—treat every run and every wicket equally. A 30 off 15 balls when chasing 140 with 8 wickets in hand is very different from 30 off 15 balls when chasing 55 off 24 balls with 3 wickets left. Researchers and analytics teams have worked on measuring match-situation pressure in several stages:

1. **Shah & Shah (2014) — *"Pressure Index in Cricket"* (*IOSR Journal of Sports and Physical Education*)**
   - Introduced an early numerical Pressure Index (PI) for limited-overs innings using dynamic match variables such as runs scored, runs required, wickets fallen, balls faced, and balls remaining.
   - Showed how pressure curves can track turning points and contextualize player contributions, though later authors noted limitations in how mathematical terms and wicket sensitivity were motivated.

2. **Bhattacharjee & Lemmer (2016) — *"Quantifying the pressure on the teams batting or bowling in the second innings of limited overs cricket matches"* (*International Journal of Sports Science & Coaching*)**
   - Formalized second-innings chase pressure indices ($PI_1, PI_2, PI_3$) comparing Current Required Run Rate (CRRR) against Initial Required Run Rate (IRRR) alongside resource exhaustion (wickets fallen and balls remaining).
   - Provided a clean, interpretable mathematical foundation for second-innings chase stress.

3. **Bhattacharjee & Talukdar (2019) — *"Predicting outcome of matches using pressure index: evidence from Twenty20 cricket"* (*Communications in Statistics - Simulation and Computation*)**
   - Applied predictive discriminant analysis to T20 pressure index values to classify match outcomes on training and holdout sets, showing that situational pressure carries predictive signal for win/loss.

4. **Bandyopadhyay & Bhattacharjee — *"Applications of higher order Markov models and Pressure Index to strategize controlled run chases in Twenty20 cricket"* (arXiv)**
   - Combined higher-order Markov chain state transitions with Pressure Index thresholds across T20 chases to identify pacing strategies that keep chase pressure within manageable bands.

5. **Machine Learning Win Probability & Commercial Analytics (e.g., CricViz)**
   - Modern T20 ball-by-ball ML studies compare interpretable baselines (Logistic Regression) with tree ensembles (Random Forest, XGBoost) using match-state features (`runs_left`, `balls_left`, `wickets_left`, `CRR`, `RRR`, venue average, and short-window momentum).
   - Commercial systems such as CricViz pair expected-score / WinViz win-probability models with contextual player ratings to separate "flat-track" stats from high-pressure impact.

---

## 2. Research Gaps Identified

From the review above, five practical gaps motivate this end-to-end project:

1. **First-Innings Pressure Blind Spot:** Most academic Pressure Index formulas ($PI_1$–$PI_3$) focus strictly on **second-innings chases** where a fixed target exists. In the **first innings**, teams still face intense pressure from falling behind venue par scores, losing early wickets, or facing consecutive dot balls—requiring a dedicated first-innings pressure formulation anchored to venue/phase par rates and wickets lost.
2. **Static Weights Without Sensitivity Checks:** Formula-based pressure indices rarely test whether player rankings stay stable when formula weights change (weight sensitivity analysis).
3. **Disconnection Between Rule-Based Pressure and Calibrated ML Win Probability:** Academic PI scores and ML win-probability models are often built separately rather than cross-checked together (e.g., checking whether ball-by-ball turning points align across both, and evaluating models with proper probability metrics like Log Loss, Brier Score, and calibration curves rather than accuracy alone).
4. **Holistic Player Evaluation (Batters + Bowlers + Repeatability + Matchups):** Many studies evaluate only batters or only single-season totals without:
   - testing whether "clutch" performance repeats across seasons (year-to-year correlation),
   - enforcing minimum-balls thresholds to avoid small-sample noise, or
   - integrating pace-vs-spin matchups, dot-ball momentum, and K-Means player archetypes.
5. **Cross-League Generalizability:** IPL-specific pressure indices and win-probability models are seldom tested out-of-domain on another T20 league (such as BBL, PSL, or CPL) to see where league scoring environments differ.

---

## 3. Research Questions (RQs)

- **RQ1 (Pressure Measurement):** Can we construct a transparent, interpretable **0–100 Pressure Index** for *both* first innings (par-anchored) and second innings (target-anchored) in IPL matches, and how sensitive are player clutch rankings to changes in the index weights?
- **RQ2 (Win Probability & Calibration):** Among Logistic Regression, Random Forest, and XGBoost trained strictly on **older IPL seasons** and tested on **newer IPL seasons** using only pre-delivery information, which model achieves the best calibrated win probability (lowest Log Loss and Brier Score, highest ROC-AUC), and which pressure features drive predictions?
- **RQ3 (Player Clutch & Repeatability):** Which IPL batters and bowlers improve or hold their performance under High/Extreme pressure compared with Low/Medium pressure (measured by stability and clutch differentials with minimum-balls rules), and is clutch performance repeatable from season to season?
- **RQ4 (Momentum, Matchups & Archetypes):**
  - Do consecutive dot balls causally/statistically increase wicket probability on subsequent balls even after controlling for comparable match states?
  - How do batter pressure splits vary against **pace vs. spin** bowling?
  - Can K-Means clustering reveal distinct, interpretable player pressure archetypes?
- **RQ5 (Cross-League Generalizability):** How well does the IPL-trained pressure and win-probability framework transfer to another T20 league (e.g., Big Bash League or Pakistan Super League from Cricsheet), and what structural differences emerge?

---

## 4. Success Measures (Evaluation Criteria)

| Area | Success Criterion | Target / Validation Method |
|---|---|---|
| **Data Integrity** | Zero data leakage; full reconciliation of renamed teams, aliases, DLS/rain matches, super overs, wides & no-balls | Automated validation checks + complete Data Dictionary (`reports/data_dictionary.md`) |
| **Temporal Generalization** | Strict chronological split (train on older IPL seasons, test on newer held-out seasons; only pre-ball features) | Zero future-ball or outcome leakage verified by code assertions |
| **Probability Quality** | Well-calibrated win probability estimates | Report **Log Loss**, **Brier Score**, **ROC-AUC**, and **Calibration Curve**; XGBoost/RF benchmarked against Logistic Regression baseline |
| **Pressure Index Robustness** | Transparent 0–100 scale (`Low`, `Medium`, `High`, `Extreme`) for 1st & 2nd innings | Spearman rank correlation across weight perturbations (sensitivity analysis) |
| **Player Analytics Rigor** | Separate Batter & Bowler pressure metrics with minimum-balls threshold + YoY repeatability | Quantified season-to-season correlation (and honest reporting if clutch skill has low YoY persistence!) |
| **Deliverables & Usability** | Reproducible Python pipeline, Power BI dashboard, live Streamlit app, academic report & viva pack | Every script runs cleanly end-to-end without fabricated numbers |

---

## 5. Explicit Scope & Limitations (Upfront Guardrails)

- **Situational vs. Psychological Pressure:** Our Pressure Index measures **observable match-situation pressure** derived from scoreboard, resources, venue, and recent events—*not* a player's internal mental or physiological state.
- **Data Scope:** Ball-by-ball records from Cricsheet (plus verified external bowling-style/metadata mapping where needed, with sources explicitly documented).
- **No Leakage Rule:** Every feature at delivery $t$ uses strictly information available *before* delivery $t$ is bowled.
