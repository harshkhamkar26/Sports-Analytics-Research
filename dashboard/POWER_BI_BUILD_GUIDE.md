# Power BI Dashboard Build Guide (7 Pages + Global Slicers)

Power BI Desktop (`2.160.1233.0`) is installed on your machine. Because `.pbix` is a proprietary binary container, all cleaned star-schema CSV tables, DAX measures, and theme JSON have been generated in `dashboard/` so you can load and render the 7-page interactive dashboard cleanly in minutes.

---

## Step 1: Import Data & Theme
1. Open **Power BI Desktop**.
2. Click **Get data → Text/CSV** and import all 8 CSVs from `dashboard/pbi_data/`:
   - `dim_matches.csv`
   - `dim_players.csv`
   - `fact_batter_situational.csv`
   - `fact_bowler_situational.csv`
   - `summary_batter_clutch_clusters.csv`
   - `summary_bowler_clutch_clusters.csv`
   - `fact_turning_points_top50.csv`
   - `fact_overview_rollups.csv`
3. Go to **View → Themes → Browse for themes** and select `dashboard/powerbi_theme.json`.
4. Create relationships in **Model View**:
   - `dim_players[player_id]` (1) → `fact_batter_situational[player_id]` (*)
   - `dim_players[player_id]` (1) → `fact_bowler_situational[player_id]` (*)
   - `dim_players[player_id]` (1) → `summary_batter_clutch_clusters[batter_id]` (*)
   - `dim_players[player_id]` (1) → `summary_bowler_clutch_clusters[bowler_id]` (*)
   - `dim_matches[match_id]` (1) → `fact_turning_points_top50[match_id]` (*)
5. Paste measures from `dashboard/dax_measures.dax` into a dedicated `_Measures` table (**Home → Enter data**).

---

## Step 2: Global Filter / Slicer Panel (Sync Across Relevant Pages)
Add a top or left slicer bar on every analytical page and use **View → Sync slicers**:
1. **Season** (`season`) — Dropdown / Slider
2. **Team** (`team` / `batting_team`) — Dropdown
3. **Player** (`dim_players[player_name]`) — Searchable Dropdown
4. **Venue** (`venue`) — Searchable Dropdown
5. **Phase** (`phase`: `Powerplay`, `Middle`, `Death`) — Tile Slicer

---

## Step 3: Build the 7 Dashboard Pages

### Page 1: Overview
- **KPI Cards:** `Total Matches` (1,243), `Avg 1st Innings Score`, `Avg Match Pressure Index`, `Overview Run Rate`, `Overview Wicket Pct`.
- **Line Chart:** `season` (X) vs `Overview Run Rate` & `Avg 1st Innings Score` (from `fact_overview_rollups` / `dim_matches`).
- **Stacked Bar Chart:** `pressure_label` (Low/Medium/High/Extreme) by `innings` showing delivery count and `Overview Wicket Pct` (confirms empirical wicket spike in High/Extreme pressure).
- **Clustered Column Chart:** `phase` (Powerplay/Middle/Death) vs `Overview Run Rate` by `innings`.

### Page 2: Batter Pressure
- **Top Bar/Lollipop Chart:** Top 15 Batters by `Batter High Pressure SR` (Visual filter: `Batter High Pressure Balls >= 150`).
- **Dumbbell / Grouped Bar Chart:** `Batter Low Pressure SR` vs `Batter High Pressure SR` by `player_name`.
- **Detail Table:** `player_name`, `Batter Balls`, `Batter Low Pressure SR`, `Batter High Pressure SR`, `Batter Clutch SR Diff`, `Batter Average`, `stability_score`, `clutch_rank`.

### Page 3: Bowler Pressure
- **Top Bar Chart:** Top 15 Bowlers by `Bowler High Pressure Econ` (ascending, Visual filter: `Bowler High Pressure Balls >= 150`).
- **Grouped Bar Chart:** `Bowler Low Pressure Econ` vs `Bowler High Pressure Econ` by `player_name`.
- **Detail Table:** `player_name`, `Bowler Legal Balls`, `Bowler Low Pressure Econ`, `Bowler High Pressure Econ`, `Bowler Clutch Econ Diff`, `Bowler Dot Pct`, `Bowler Wickets`, `stability_score`.

### Page 4: Player Comparison
- **Two Independent Player Slicers** (or disconnected copy of `dim_players` for Player A vs Player B).
- **Side-by-Side KPI Cards:** Low SR/Econ, High SR/Econ, Clutch Diff, Stability Score, Archetype.
- **Grouped Column Chart:** Performance across `phase` (`Powerplay`, `Middle`, `Death`) and `pressure_regime` (`Low/Medium`, `High/Extreme`).

### Page 5: Match Turning Points
- **Match Slicer:** `match_id` + `date` + `venue` (from `fact_turning_points_top50`).
- **Dual-Axis Line Chart:** X = `match_ball_idx`, Primary Y = `Chasing Win Prob Pct`, Secondary Y = `Delivery Pressure Index`.
- **Top Turning-Point Balls Table:** `innings`, `over_display`, `legal_ball_in_over`, `batter`, `bowler`, `runs_total`, `is_wicket`, `pressure_index`, `team2_win_prob`, `wp_swing` (sorted by `abs_wp_swing` descending).

### Page 6: Player Clusters
- **Scatter Plot (Batters):** `summary_batter_clutch_clusters` — X = `low_sr`, Y = `high_sr`, Legend = `archetype`, Size = `total_balls`, Tooltip = `batter`, `stability_score`, `high_avg`.
- **Scatter Plot (Bowlers):** `summary_bowler_clutch_clusters` — X = `low_econ`, Y = `high_econ`, Legend = `archetype`, Size = `total_balls`, Tooltip = `bowler`, `stability_score`, `high_dot_pct`.
- **Summary Cards/Table:** Cluster counts and average metrics by `archetype`.

### Page 7: Matchups (Pace vs Spin Under Pressure)
- **Filter:** `bowling_category` (`Pace` vs `Spin`).
- **Clustered Column Chart:** `bowling_category` × `pressure_regime` showing `Batter Strike Rate` and `Batter Dot Pct`.
- **Scatter Plot:** Player High-Pressure SR vs Pace vs High-Pressure SR vs Spin (from `data/processed/matchup_batter_pace_spin.csv`).
- **Matrix Visual:** Rows = `player_name`, Columns = `bowling_category` + `pressure_regime`, Values = `Batter Strike Rate`, `Batter Average`, `Batter Balls`.
