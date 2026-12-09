# Viva Questions & Model Answers — Pressure-Based IPL Performance Analytics

### Q1. How is your Pressure Index different from a player's mental stress?
**Answer:** Our Pressure Index measures **observable match-situation pressure** computed strictly from scoreboard state, remaining balls/wickets, prior venue par, and recent dot balls. It does not measure a player's internal psychology, heart rate, or nerves—we explicitly state this as a core scope limitation.

### Q2. Why did you build separate Pressure Index formulas for 1st and 2nd innings?
**Answer:** In the 2nd innings, teams chase a known fixed target, so Required Run Rate (`RRR`) and `RRR - CRR` dominate pressure. In the 1st innings, there is no target yet, so pressure arises from falling behind the **prior venue-and-phase par run rate** and losing wickets early. Using one formula for both would distort 1st-innings pressure.

### Q3. How did you prevent data leakage in feature engineering and modeling?
**Answer:** Three strict rules: (1) Every cumulative scoreboard, partnership, and dot-streak feature is shifted so delivery $t$ only uses deliveries $1 \dots t-1$; (2) Venue par scores and player form rolling windows use only matches played strictly *before* the current match date; (3) Models are trained on older seasons (`2008–2022`), tuned/early-stopped on `2023`, and evaluated on held-out newer seasons (`2024–2026`).

### Q4. Why did Logistic Regression outperform XGBoost and Random Forest on the 2024–2026 test set?
**Answer:** Average 1st-innings IPL scores rose sharply from ~150–170 in earlier seasons to **195.7 in 2026**. Tree models split on fixed historical run thresholds learned on 2008–2022 and struggle to extrapolate smoothly in new scoring regimes, whereas Logistic Regression fits smooth linear log-odds on continuous rate differentials (`rrr`, `rrr_minus_crr`, `inn1_par_gap_rr`), achieving lower Log Loss (`0.5179` vs `0.5433`) and better calibration.

### Q5. Why evaluate with Log Loss, Brier Score, ROC-AUC, and Calibration Curves instead of just Accuracy?
**Answer:** Accuracy throws away confidence and uses an arbitrary 50% cutoff—saying 51% vs 99% looks identical to accuracy. **Log Loss** and **Brier Score** are strictly proper scoring rules that reward well-calibrated probabilities, **ROC-AUC** measures ranking separation, and **Calibration Curves** verify whether predicted 70% win probabilities actually win ~70% of the time.

### Q6. How do you know your 0–100 Pressure Index actually captures real cricket pressure?
**Answer:** Two independent checks: (1) Empirical outcomes—wicket rate more than doubles from `4.17` per 100 balls in `Low` to `9.67` in `Extreme` pressure; (2) Weight sensitivity—across 5 different weight schemes, player clutch rankings keep Spearman $\rho$ between `0.878` and `0.967`.

### Q7. How did you handle wides, no-balls, super overs, and DLS matches?
**Answer:** Wides and no-balls do not increment `balls_bowled` (legal deliveries), while no-balls *do* count as balls faced by batters (`is_batter_ball = 1 - is_wide`), matching official cricket laws. Super overs (34 innings) are separated so they don't skew 20-over stats. Rain-affected DLS matches (`23`) keep exact `target_runs` and `target_overs` converted via cricket overs notation (`9.2` overs = `56` balls).

### Q8. Why did you enforce a minimum-balls rule in player rankings?
**Answer:** A batter facing 12 balls under high pressure can hit two sixes and post a 250+ strike rate purely by luck. Requiring at least **150 Low/Med balls and 150 High/Extreme balls** removes tiny-sample noise.

### Q9. Does "clutch performance" repeat across IPL seasons?
**Answer:** Baseline skill repeats strongly (Bowler Low-Pressure Economy $r=0.499$, Batter Low-Pressure SR $r=0.381$), and Bowler High-Pressure Economy repeats moderately ($r=0.278, p<0.0001$). However, Batter Clutch SR differential (`High - Low`) has weak YoY correlation ($r=0.109, p=0.218$), showing that apparent single-season batting clutch uplift has substantial random variance.

### Q10. Why did Tilak Varma or S Nadeem rank high on Clutch Score while stars like Bumrah/Narine ranked slightly differently?
**Answer:** Our Clutch Score rewards both absolute High-Pressure skill *and* positive uplift vs a player's own Low-Pressure baseline (`sr_diff` or `-econ_diff`). All-phase elites like Bumrah/Narine are already ultra-economical in Low Pressure (~6–6.5), leaving smaller negative `econ_diff` than bowlers whose Low Econ is higher (~8–10) and who tighten dramatically under pressure. Reporting *both* absolute High-Pressure metrics and differentials makes both viewpoints transparent.

### Q11. Did consecutive dot balls actually increase next-ball wicket probability?
**Answer:** Surprisingly, no! Even after controlling for identical match strata (`innings × phase × wickets_left × pressure_zone`), next-ball wicket % moved from `5.16%` (0 prior dots) to `4.57%` (4+ prior dots), with adjusted Logistic Regression Odds Ratio `0.972`. Dot streaks reflect defensive containment or tough bowling spells where subsequent dot probability jumps (`33.4%` → `48.5%`), rather than an automatic dismissal spike.

### Q12. Where did your bowling-style (pace vs. spin) data come from, and what was the coverage?
**Answer:** Cricsheet does not include bowling styles natively, so we merged `player_meta.csv` from `mavaali/cricket-mcp` (compiled from ESPNCricinfo via `cricketdata`) on Cricsheet's unique `cricsheet_id`, achieving **99.26% legal-ball coverage** across IPL history.

### Q13. What difference did you observe between Pace and Spin under high pressure?
**Answer:** Against Spin, batter strike rate dropped from `127.50` (Low/Med) to `121.25` (High/Extreme) while dot-ball % jumped from `34.0%` to `38.5%`. Against Pace, strike rate held around `137` while batting average plunged from `29.86` to `18.36` due to high-risk boundary attempts.

### Q14. How did you name the K-Means clusters?
**Answer:** We standardized player low/high metrics, checked Silhouette scores for $k=3,4,5$, chose $k=4$, and named clusters strictly from observed centroid profiles (e.g., `Clutch Accelerators` had avg High SR `167.98` and `+35.99` SR uplift; `Pressure Containers` dropped economy from `8.47` to `7.32`).

### Q15. How well did the IPL framework generalize to the Big Bash League (BBL)?
**Answer:** Evaluated zero-shot on **662 BBL matches (153,205 deliveries)** without retraining, our IPL models achieved **Pooled Log Loss = 0.5270, Brier = 0.1797, ROC-AUC = 0.8044**, showing strong structural transferability despite BBL's lower overall scoring rate (`8.14` vs IPL `8.47`).
