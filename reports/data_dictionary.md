# Data Dictionary — IPL Ball-by-Ball & Match Datasets

**Source:** Cricsheet (`https://cricsheet.org/downloads/ipl_json.zip` & `https://cricsheet.org/register/people.csv`)  
**Download Date:** 2026-12-08 (manifest recorded in `data/raw/download_manifest.json`)  
**License:** Open Data Commons Attribution License (**ODC-By**) for match JSON and People Register.

---

## 1. Cleaning & Standardization Rules Applied (`src/phase2_data.py`)

1. **Renamed Teams:**
   - `Delhi Daredevils` → `Delhi Capitals`
   - `Kings XI Punjab` → `Punjab Kings`
   - `Royal Challengers Bangalore` → `Royal Challengers Bengaluru`
   - `Rising Pune Supergiants` → `Rising Pune Supergiant`
   - Historical defunct franchises (`Deccan Chargers`, `Pune Warriors`, `Kochi Tuskers Kerala`, `Gujarat Lions`) are kept distinct rather than merged into later franchises.
2. **Renamed / Variant Venues:**
   - `Feroz Shah Kotla, Delhi` / `Arun Jaitley Stadium` → `Arun Jaitley Stadium, Delhi`
   - `M Chinnaswamy Stadium, Bangalore` → `M Chinnaswamy Stadium, Bengaluru`
   - `Punjab Cricket Association Stadium, Mohali, Chandigarh` / `...IS Bindra Stadium, Mohali, Chandigarh` → `Punjab Cricket Association IS Bindra Stadium, Mohali`
   - `Sardar Patel Stadium, Motera, Ahmedabad` → `Narendra Modi Stadium, Ahmedabad`
   - `Subrata Roy Sahara Stadium, Pune` → `Maharashtra Cricket Association Stadium, Pune`
3. **Player Name Resolution:**
   - Every batter, non-striker, bowler, and dismissed player is mapped via Cricsheet's match `info.registry.people` to their unique 8-character Cricsheet `identifier` and canonical `unique_name` from `people.csv` (merging aliases such as `NA Saini` / `Navdeep Saini`, `Arshad Khan` / `Arshad Khan (2)`, and `S Arora` / `Salil Arora`).
4. **Season Normalization:**
   - Multi-year season strings (`2007/08` → `2008`, `2009/10` → `2010`, `2020/21` → `2020`) are normalized to integer IPL season years (`2008`–`2026`).
5. **Rain-Affected (DLS) & Abandoned Matches:**
   - DLS matches (`outcome.method == "D/L"`, 23 matches) retain `is_dls = 1`, exact `target_runs`, and `target_overs` converted to `max_balls` using cricket overs notation (e.g., `9.2` overs = 56 balls).
   - `no result` matches (9 matches) are kept in the cleaned archive with `batting_team_won = NaN` and excluded from win-probability training/evaluation.
6. **Super Overs & Ties:**
   - Super over innings (34 super-over innings across 16 tied matches) are separated into `data/processed/ipl_super_overs.csv` so regular 20-over ball-by-ball metrics are never distorted.
   - `batting_team_won` is `NaN` for ties/no-results (`batting_team_won_incl_so` includes super-over eliminator outcomes).
7. **Wides & No-Balls:**
   - `is_legal_ball = 1` only when `wides == 0` and `noballs == 0` (used for bowler overs and balls remaining).
   - `is_batter_ball = 1` when `wides == 0` (in cricket laws, no-balls count as balls faced by the batter; wides do not).
   - `runs_bowler_conceded = runs_batter + wides + noballs` (excludes byes, legbyes, and penalty runs).
   - `is_bowler_wicket = 1` only for `bowled`, `caught`, `caught and bowled`, `lbw`, `stumped`, `hit wicket` (excludes `run out`, `retired hurt`, etc.).

---

## 2. Table 1: `data/processed/ipl_matches_clean.csv` (1,243 rows)

| Column | Type | Description |
|---|---|---|
| `match_id` | int | Cricsheet unique match identifier |
| `date` | string | Match start date (`YYYY-MM-DD`) |
| `season` | int | Normalized IPL season year (`2008`–`2026`) |
| `season_raw` | string | Original Cricsheet season label |
| `city`, `venue`, `venue_raw` | string | City, standardized stadium name, and raw stadium string |
| `team1`, `team2` | string | Standardized competing team names |
| `toss_winner`, `toss_decision` | string | Toss winner (standardized) and `bat`/`field` |
| `winner`, `eliminator` | string | Match winner; super-over winner if tied |
| `outcome_result`, `outcome_method` | string | `win`/`tie`/`no result` and `normal`/`D/L` |
| `is_dls`, `has_super_over` | int (0/1) | Flags for DLS rain adjustment and super overs |
| `win_by_runs`, `win_by_wickets` | float | Official victory margin |
| `match_stage`, `is_playoff` | string / int | `League` vs playoff stage (`Qualifier 1`, `Eliminator`, `Final`, etc.) |
| `innings1_*`, `innings2_*` | mixed | Team, runs, wickets, legal balls for each regular innings |
| `target_runs`, `target_overs` | float | Official 2nd-innings chase target (reflects DLS when applicable) |

---

## 3. Table 2: `data/processed/ipl_deliveries_clean.csv` (295,557 rows)

| Column | Type | Description |
|---|---|---|
| `match_id`, `date`, `season`, `venue`, `city` | mixed | Match metadata |
| `match_stage`, `is_playoff`, `is_dls` | mixed | Stage and DLS indicator |
| `innings` | int | `1` or `2` (regular innings only; super overs in `ipl_super_overs.csv`) |
| `batting_team`, `bowling_team` | string | Standardized team names |
| `over`, `over_display` | int | 0-indexed over (`0`–`19`) and 1-indexed display over (`1`–`20`) |
| `ball_seq_in_over`, `legal_ball_in_over` | int | Raw delivery sequence in over; legal ball counter (`1`–`6`, or `7` in 4 historical umpire miscounts) |
| `batter`, `batter_id` | string | Canonical player name and Cricsheet ID |
| `non_striker`, `non_striker_id` | string | Canonical non-striker name and Cricsheet ID |
| `bowler`, `bowler_id` | string | Canonical bowler name and Cricsheet ID |
| `runs_batter`, `runs_extras`, `runs_total` | int | Batter runs, extra runs, and total team runs on delivery |
| `runs_bowler_conceded` | int | `runs_batter + wides + noballs` |
| `wides`, `noballs`, `byes`, `legbyes`, `penalty` | int | Breakdown of extras |
| `is_wide`, `is_noball` | int (0/1) | Extra delivery indicators |
| `is_legal_ball`, `is_batter_ball` | int (0/1) | Legal delivery flag; batter ball-faced flag |
| `is_dot_ball`, `is_batter_dot` | int (0/1) | Legal ball with `0` total runs; batter ball with `0` batter runs |
| `is_four`, `is_six`, `is_boundary` | int (0/1) | Boundary flags (`runs_batter == 4`, `== 6`, or either) |
| `is_wicket`, `player_out`, `player_out_id`, `wicket_kind`, `is_bowler_wicket` | mixed | Dismissal details |
| `target_runs`, `target_overs`, `max_balls` | float/int | Chase target and innings ball limit (`120` or DLS adjusted) |
| `batting_team_won`, `batting_team_won_incl_so` | float | Target outcome (`1.0`/`0.0`/`NaN`) |
