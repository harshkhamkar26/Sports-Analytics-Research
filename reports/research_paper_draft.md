# Quantifying Situational Match Pressure and Calibrated Win Probability in T20 Cricket: Evidence from 19 IPL Seasons and Cross-League Validation

**Authors:** Student Researcher & Project Mentor  
**Target Venue:** Academic Research Paper Draft (IEEE / Sports Analytics Track)

---

## Abstract
Conventional cricket statistics evaluate runs scored and wickets conceded uniformly across match contexts, obscuring whether performance occurred during low-leverage overs or high-stakes turning points. We introduce a unified, strictly pre-delivery **0–100 Pressure Index (PI)** covering both first-innings target setting (anchored to expanding Bayesian-shrunk venue/phase par rates) and second-innings chases across **1,243 Indian Premier League (IPL) matches (295,557 deliveries, 2008–2026)** sourced from Cricsheet. Empirical validation confirms that wicket probability per 100 legal balls rises monotonically from **4.17 (`Low`)** to **9.67 (`Extreme`)**, and player rankings remain robust across five weight-perturbation schemes (Spearman $\rho \in [0.878, 0.967]$). Benchmarking **Logistic Regression, Random Forest, and XGBoost** under a strict chronological split (2008–2022 train, 2023 validation, 2024–2026 held-out test), we find that regularized **Logistic Regression** achieves superior calibration and generalization (**Pooled Log Loss = 0.5179, Brier = 0.1755, ROC-AUC = 0.8155**; second-innings **ROC-AUC = 0.9149**) during the post-2024 high-scoring IPL era. Player-level analyses reveal that while baseline economy/scoring and bowlers' high-pressure economy repeat across consecutive seasons ($r = 0.2784, p < 0.0001$), batters' single-season clutch strike-rate differential shows weak persistence ($r = 0.1087, p = 0.218$). Stratified matching and adjusted logistic regression further show that consecutive dot-ball streaks indicate scoring containment rather than elevated immediate next-ball dismissal odds (adjusted OR = $0.972$). Finally, zero-shot transfer to **662 Big Bash League (BBL) matches** achieves **ROC-AUC = 0.8044** and **Log Loss = 0.5270**, demonstrating strong structural transferability across T20 competitions.

---

## 1. Introduction
In Twenty20 (T20) cricket, match leverage varies dramatically from delivery to delivery. Scoring 18 runs in the final two overs of a tight chase carries far greater win-probability impact than scoring 18 runs when a batting side needs 12 off 30 balls with eight wickets in hand. Despite this, standard player leaderboards rely on context-blind aggregates such as career strike rate and economy rate.

Building on foundational Pressure Index research by Shah & Shah (2014) and Bhattacharjee & Lemmer (2016), this study addresses four gaps:
1. Extending ball-by-ball pressure modeling symmetrically to the **first innings** using strictly prior venue-phase par benchmarks.
2. Auditing **weight sensitivity** and **empirical risk alignment** of the Pressure Index.
3. Evaluating **chronological win-probability calibration** under modern T20 scoring inflation (2024–2026).
4. Testing **year-over-year clutch repeatability**, **pace-vs-spin pressure splits**, **dot-ball momentum**, **K-Means player archetypes**, and **out-of-domain transfer to the Big Bash League (BBL)**.

---

## 2. Related Work
- **Shah & Shah (2014)** (*IOSR Journal of Sports and Physical Education*) proposed an early numerical Pressure Index incorporating runs, wickets, and balls remaining to contextualize limited-overs contributions.
- **Bhattacharjee & Lemmer (2016)** (*International Journal of Sports Science & Coaching*) formalized second-innings pressure measures ($PI_1, PI_2, PI_3$) contrasting Current Required Run Rate against Initial Required Run Rate and resource depletion.
- **Bhattacharjee & Talukdar (2019)** (*Communications in Statistics - Simulation and Computation*) applied discriminant analysis to T20 pressure indices for match outcome prediction.
- **Bandyopadhyay & Bhattacharjee** combined higher-order Markov chains with Pressure Index thresholds to analyze controlled T20 run chases.
- **Machine Learning Win Probability:** Recent IPL studies compare Logistic Regression against tree ensembles (Random Forest, XGBoost), though many overlook strict temporal splits, probability calibration, and regime shifts.

---

## 3. Data & Leakage-Free Methodology

### 3.1 Dataset & Cleaning
We collected **1,243 IPL matches** (2008–2026; 295,557 regular deliveries; 175 super-over deliveries) and **662 BBL matches** (153,205 deliveries) from Cricsheet (ODC-By license, downloaded 2026-12-08). Cleaning standardized renamed franchises (`Delhi Daredevils`→`Delhi Capitals`, `Kings XI Punjab`→`Punjab Kings`, `Royal Challengers Bangalore`→`Royal Challengers Bengaluru`, `Rising Pune Supergiants`→`Rising Pune Supergiant`), merged renamed venues, canonicalized player identities via Cricsheet `people.csv` registry IDs, separated super overs, and preserved 23 DLS matches with exact cricket overs-to-balls conversion.

### 3.2 Strict Pre-Delivery Features
Every feature at delivery $t$ uses exclusively information observed prior to delivery $t$: cumulative score, wickets remaining, legal balls bowled/remaining, `CRR`, `RRR`, `RRR - CRR`, consecutive dot balls, rolling 6/12/18-ball runs/dots/wickets, partnership runs/balls, match importance (`1.0` league, `1.25` playoff, `1.5` final), expanding empirical-Bayes prior venue par (`m=5` matches), and rolling 10-match prior player form.

### 3.3 Dual-Innings Pressure Index (0–100)
Each delivery receives four normalized $[0,1]$ components:
- **Innings 1:** $PI_1 = 100 \times (0.35\,C_{\text{pace}} + 0.30\,C_{\text{wkts}} + 0.20\,C_{\text{mom}} + 0.15\,C_{\text{stage}})$, where $C_{\text{pace}}$ measures deficit relative to prior venue-phase par run rate.
- **Innings 2:** $PI_2 = 100 \times (0.40\,C_{\text{RRR}} + 0.30\,C_{\text{wkts}} + 0.15\,C_{\text{mom}} + 0.15\,C_{\text{crunch}})$.

Zones are defined as **Low** $[0,25)$, **Medium** $[25,50)$, **High** $[50,75)$, and **Extreme** $[75,100]$.

---

## 4. Results & Discussion

### 4.1 Pressure Index Validation & Sensitivity
Across all 295,557 IPL deliveries, empirical wicket rates rise sharply by zone: **4.17%** (`Low`), **5.05%** (`Medium`), **7.03%** (`High`), and **9.67%** (`Extreme`). Across four perturbed weight schemes (Pace/RRR-Heavy, Wicket-Heavy, Momentum-Heavy, Stage-Heavy), career rankings (min 250 high-pressure balls; 53 batters, 67 bowlers) yield Spearman correlations of **0.878–0.959** (batters) and **0.930–0.967** (bowlers).

### 4.2 Win Probability & Regime Shift (2024–2026 Held-Out Test)
| Model | Inn 1 LogLoss | Inn 1 AUC | Inn 2 LogLoss | Inn 2 AUC | Pooled LogLoss | Pooled Brier | Pooled AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | **0.6402** | **0.7137** | **0.3855** | **0.9149** | **0.5179** | **0.1755** | **0.8155** |
| Random Forest | 0.6563 | 0.7074 | 0.4211 | 0.9059 | 0.5434 | 0.1844 | 0.7964 |
| XGBoost | 0.6553 | 0.7051 | 0.4220 | 0.9094 | 0.5433 | 0.1847 | 0.7947 |

A striking empirical finding is that **Logistic Regression outperforms both Random Forest and XGBoost on 2024–2026**. Because IPL first-innings scoring surged to **195.7 runs** by 2026 (vs ~150–170 historically), axis-aligned tree thresholds learned on 2008–2022 saturate on high-run totals, whereas smooth linear log-odds on `rrr`, `rrr_minus_crr`, and `inn1_par_gap_rr` extrapolate reliably.

### 4.3 Player Clutch Repeatability, Clusters, Matchups & Momentum
- **Repeatability:** Baseline skill is strongly repeatable (Low-Pressure Bowler Economy $r=0.4987$, Batter SR $r=0.3812$; $p \le 10^{-5}$). Bowler High-Pressure Economy persists significantly ($r=0.2784, p<0.0001$), whereas Batter Clutch SR Differential (`High - Low`) is non-significant ($r=0.1087, p=0.218$), cautioning against over-interpreting single-season batter clutch swings.
- **K-Means Archetypes ($k=4$):** Identifies 4 distinct batter groups (`Clutch Accelerators` $n=14$, `Crisis Anchors` $n=25$, `Steady Accumulators` $n=31$, `Low-Pressure Front-Runners` $n=15$) and 4 bowler groups (`Pressure Containers`, `Clutch Improvers`, `Pressure Strike Bowlers`, `High-Variance / Exposed`).
- **Pace vs. Spin (99.26% ball coverage via `player_meta.csv`):** High pressure compresses scoring more severely against Spin (SR drops `127.50` → `121.25`, dot% `34.02%` → `38.46%`) than against Pace (`136.92` → `137.40`), though batting average drops heavily against both (`~30` → `18.4–19.8`).
- **Dot-Ball Momentum:** Controlling for matched `(innings, phase, wickets_left, pressure_zone)` strata, next-ball wicket probability does *not* increase after consecutive dot streaks (`0` dots: `5.16%`; `4+` dots: `4.57%`; adjusted logistic OR = `0.972`), whereas subsequent dot probability climbs from `33.4%` to `48.5%`.
- **Cross-League Validation (BBL):** Zero-shot evaluation on 662 BBL matches yields **Pooled LogLoss = 0.5270, Brier = 0.1797, ROC-AUC = 0.8044** despite BBL's lower run rate (`8.14` vs `8.47`).

---

## 5. Limitations
1. **Situational vs. Psychological Pressure:** The Pressure Index measures external scoreboard and tactical stress, not cognitive arousal or heart rate.
2. **Unobserved Match Factors:** Pitch deterioration during a match, dew, and mid-innings tactical substitutions (e.g., IPL Impact Player rule from 2023+) are not explicitly coded.
3. **Sample Size in Clutch Splits:** Even with 150-ball career cutoffs, high-pressure sample sizes per season remain modest.

---

## 6. Conclusion
Combining a transparent dual-innings Pressure Index with calibrated chronological win-probability modeling bridges classical cricket statistics and modern machine learning. Regularized linear log-odds resist scoring-era drift, bowler containment under pressure shows genuine year-over-year persistence, and the framework transfers robustly to an independent T20 league.

---

## References
1. Shah, P., & Shah, M. (2014). *Pressure Index in Cricket*. IOSR Journal of Sports and Physical Education.
2. Bhattacharjee, D., & Lemmer, H. H. (2016). *Quantifying the pressure on the teams batting or bowling in the second innings of limited overs cricket matches*. International Journal of Sports Science & Coaching.
3. Bhattacharjee, D., & Talukdar, P. (2019). *Predicting outcome of matches using pressure index: evidence from Twenty20 cricket*. Communications in Statistics - Simulation and Computation.
4. Bandyopadhyay, R., & Bhattacharjee, D. *Applications of higher order Markov models and Pressure Index to strategize controlled run chases in Twenty20 cricket*. arXiv.
5. Cricsheet (2026). *Ball-by-ball IPL & BBL Datasets and People Register* (ODC-By License). https://cricsheet.org/
6. Hyndman, R. J., et al. (`cricketdata`) & `mavaali/cricket-mcp` (`player_meta.csv`). *Player Bowling Style Metadata*.
