"""
Phase 2: Download, Clean, Standardize, and Validate Cricsheet IPL Data.
Produces:
  - data/processed/ipl_matches_clean.csv
  - data/processed/ipl_deliveries_clean.csv
  - data/processed/ipl_super_overs.csv
  - data/processed/data_validation_report.json
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_JSON_DIR = ROOT / "data" / "raw" / "ipl_json"
PEOPLE_CSV = ROOT / "data" / "raw" / "people.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

TEAM_RENAME_MAP = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}

VENUE_RENAME_MAP = {
    "Feroz Shah Kotla, Delhi": "Arun Jaitley Stadium, Delhi",
    "Arun Jaitley Stadium": "Arun Jaitley Stadium, Delhi",
    "M Chinnaswamy Stadium, Bangalore": "M Chinnaswamy Stadium, Bengaluru",
    "Punjab Cricket Association Stadium, Mohali, Chandigarh": "Punjab Cricket Association IS Bindra Stadium, Mohali",
    "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh": "Punjab Cricket Association IS Bindra Stadium, Mohali",
    "Sardar Patel Stadium, Motera, Ahmedabad": "Narendra Modi Stadium, Ahmedabad",
    "Subrata Roy Sahara Stadium, Pune": "Maharashtra Cricket Association Stadium, Pune",
}

SEASON_MAP = {
    "2007/08": 2008,
    "2009/10": 2010,
    "2020/21": 2020,
}

BOWLER_WICKET_KINDS = {
    "bowled",
    "caught",
    "caught and bowled",
    "lbw",
    "stumped",
    "hit wicket",
}


def standardize_team(name: str | None) -> str | None:
    if name is None:
        return None
    return TEAM_RENAME_MAP.get(name, name)


def standardize_venue(name: str | None) -> str | None:
    if name is None:
        return None
    return VENUE_RENAME_MAP.get(name, name)


def parse_season(raw_season) -> int:
    s = str(raw_season).strip()
    if s in SEASON_MAP:
        return SEASON_MAP[s]
    return int(s)


def load_people_lookup() -> dict[str, dict[str, str]]:
    people_df = pd.read_csv(PEOPLE_CSV, dtype=str).fillna("")
    lookup = {}
    for row in people_df.itertuples(index=False):
        lookup[row.identifier] = {
            "unique_name": row.unique_name or row.name,
            "key_cricinfo": row.key_cricinfo,
        }
    return lookup


def canonical_player(raw_name: str | None, registry: dict[str, str], people: dict[str, dict[str, str]]) -> tuple[str | None, str | None]:
    if not raw_name:
        return None, None
    pid = registry.get(raw_name)
    if pid and pid in people:
        return people[pid]["unique_name"], pid
    return raw_name, pid


def overs_to_balls(overs_val) -> int:
    """Convert cricket overs notation (e.g., 9.2 = 9 overs + 2 balls) to integer balls."""
    s = str(overs_val).strip()
    if "." in s:
        whole, frac = s.split(".", 1)
        return int(whole) * 6 + int(frac[:1])
    return int(s) * 6


def classify_stage(event_info: dict) -> str:
    stage = str(event_info.get("stage", "") or "").strip()
    if stage:
        return stage
    return "League"


def process_all_matches() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    people = load_people_lookup()
    json_files = sorted(glob.glob(str(RAW_JSON_DIR / "*.json")), key=lambda p: int(Path(p).stem) if Path(p).stem.isdigit() else 0)

    match_rows = []
    delivery_rows = []
    super_over_rows = []

    player_name_aliases: dict[str, set[str]] = {}

    for fp in json_files:
        match_id = int(Path(fp).stem) if Path(fp).stem.isdigit() else Path(fp).stem
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)

        info = data.get("info", {})
        dates = info.get("dates", [])
        match_date = dates[0] if dates else None
        season_raw = str(info.get("season", ""))
        season = parse_season(season_raw)

        venue_raw = info.get("venue", "")
        venue = standardize_venue(venue_raw)
        city = info.get("city", "")

        raw_teams = info.get("teams", [])
        team1_raw = raw_teams[0] if len(raw_teams) > 0 else None
        team2_raw = raw_teams[1] if len(raw_teams) > 1 else None
        team1 = standardize_team(team1_raw)
        team2 = standardize_team(team2_raw)

        toss = info.get("toss", {})
        toss_winner = standardize_team(toss.get("winner"))
        toss_decision = toss.get("decision")

        outcome = info.get("outcome", {})
        winner = standardize_team(outcome.get("winner"))
        eliminator = standardize_team(outcome.get("eliminator"))
        outcome_result = outcome.get("result", "win" if winner else "unknown")
        outcome_method = outcome.get("method", "normal")
        is_dls = int(outcome_method == "D/L")
        by = outcome.get("by", {})
        win_by_runs = by.get("runs")
        win_by_wickets = by.get("wickets")

        event_info = info.get("event", {})
        match_stage = classify_stage(event_info)
        is_playoff = int(match_stage != "League")

        registry = info.get("registry", {}).get("people", {})
        for raw_p, pid in registry.items():
            player_name_aliases.setdefault(pid, set()).add(raw_p)

        innings_list = data.get("innings", [])
        has_super_over = int(any(inn.get("super_over", False) for inn in innings_list))

        inn_summary = {1: {}, 2: {}}
        regular_inn_counter = 0

        for idx, inn in enumerate(innings_list, start=1):
            is_so = bool(inn.get("super_over", False))
            bat_team = standardize_team(inn.get("team"))
            bowl_team = team2 if bat_team == team1 else team1

            if not is_so:
                regular_inn_counter += 1
                innings_num = regular_inn_counter
            else:
                innings_num = idx

            target_obj = inn.get("target", {})
            target_runs = target_obj.get("runs")
            target_overs = target_obj.get("overs")
            max_balls = overs_to_balls(target_overs) if target_overs is not None else 120

            total_runs = 0
            total_wickets = 0
            total_legal_balls = 0

            if winner is not None:
                bat_won_regular = float(bat_team == winner)
                bat_won_incl_so = float(bat_team == winner)
            elif outcome_result == "tie" and eliminator is not None:
                bat_won_regular = float("nan")
                bat_won_incl_so = float(bat_team == eliminator)
            else:
                bat_won_regular = float("nan")
                bat_won_incl_so = float("nan")

            for over_obj in inn.get("overs", []):
                over_num = int(over_obj["over"])
                legal_in_over = 0
                for seq_idx, d in enumerate(over_obj.get("deliveries", []), start=1):
                    batter, batter_id = canonical_player(d.get("batter"), registry, people)
                    non_striker, non_striker_id = canonical_player(d.get("non_striker"), registry, people)
                    bowler, bowler_id = canonical_player(d.get("bowler"), registry, people)

                    runs = d.get("runs", {})
                    runs_batter = int(runs.get("batter", 0))
                    runs_extras = int(runs.get("extras", 0))
                    runs_total = int(runs.get("total", 0))

                    extras = d.get("extras", {})
                    wides = int(extras.get("wides", 0))
                    noballs = int(extras.get("noballs", 0))
                    byes = int(extras.get("byes", 0))
                    legbyes = int(extras.get("legbyes", 0))
                    penalty = int(extras.get("penalty", 0))

                    is_wide = int(wides > 0)
                    is_noball = int(noballs > 0)
                    is_legal = int(is_wide == 0 and is_noball == 0)
                    is_batter_ball = int(is_wide == 0)

                    if is_legal:
                        legal_in_over += 1
                        total_legal_balls += 1

                    runs_bowler = runs_batter + wides + noballs
                    total_runs += runs_total

                    wickets = d.get("wickets", [])
                    is_wicket = int(len(wickets) > 0)
                    player_out = None
                    player_out_id = None
                    wicket_kind = None
                    is_bowler_wicket = 0
                    if wickets:
                        w0 = wickets[0]
                        player_out, player_out_id = canonical_player(w0.get("player_out"), registry, people)
                        wicket_kind = w0.get("kind")
                        is_bowler_wicket = int(wicket_kind in BOWLER_WICKET_KINDS)
                        total_wickets += len(wickets)

                    row = {
                        "match_id": match_id,
                        "date": match_date,
                        "season": season,
                        "venue": venue,
                        "city": city,
                        "match_stage": match_stage,
                        "is_playoff": is_playoff,
                        "is_dls": is_dls,
                        "innings": innings_num,
                        "is_super_over": int(is_so),
                        "batting_team": bat_team,
                        "bowling_team": bowl_team,
                        "over": over_num,
                        "over_display": over_num + 1,
                        "ball_seq_in_over": seq_idx,
                        "legal_ball_in_over": legal_in_over if is_legal else 0,
                        "batter": batter,
                        "batter_id": batter_id,
                        "non_striker": non_striker,
                        "non_striker_id": non_striker_id,
                        "bowler": bowler,
                        "bowler_id": bowler_id,
                        "runs_batter": runs_batter,
                        "runs_extras": runs_extras,
                        "runs_total": runs_total,
                        "runs_bowler_conceded": runs_bowler,
                        "wides": wides,
                        "noballs": noballs,
                        "byes": byes,
                        "legbyes": legbyes,
                        "penalty": penalty,
                        "is_wide": is_wide,
                        "is_noball": is_noball,
                        "is_legal_ball": is_legal,
                        "is_batter_ball": is_batter_ball,
                        "is_dot_ball": int(is_legal == 1 and runs_total == 0),
                        "is_batter_dot": int(is_batter_ball == 1 and runs_batter == 0),
                        "is_four": int(runs_batter == 4),
                        "is_six": int(runs_batter == 6),
                        "is_boundary": int(runs_batter in (4, 6)),
                        "is_wicket": is_wicket,
                        "player_out": player_out,
                        "player_out_id": player_out_id,
                        "wicket_kind": wicket_kind,
                        "is_bowler_wicket": is_bowler_wicket,
                        "target_runs": target_runs,
                        "target_overs": target_overs,
                        "max_balls": max_balls,
                        "batting_team_won": bat_won_regular,
                        "batting_team_won_incl_so": bat_won_incl_so,
                    }
                    if is_so:
                        super_over_rows.append(row)
                    else:
                        delivery_rows.append(row)

            if not is_so and innings_num in (1, 2):
                inn_summary[innings_num] = {
                    "team": bat_team,
                    "runs": total_runs,
                    "wickets": total_wickets,
                    "legal_balls": total_legal_balls,
                    "target_runs": target_runs,
                    "target_overs": target_overs,
                }

        match_rows.append({
            "match_id": match_id,
            "date": match_date,
            "season": season,
            "season_raw": season_raw,
            "city": city,
            "venue": venue,
            "venue_raw": venue_raw,
            "team1": team1,
            "team2": team2,
            "team1_raw": team1_raw,
            "team2_raw": team2_raw,
            "toss_winner": toss_winner,
            "toss_decision": toss_decision,
            "winner": winner,
            "eliminator": eliminator,
            "outcome_result": outcome_result,
            "outcome_method": outcome_method,
            "is_dls": is_dls,
            "has_super_over": has_super_over,
            "win_by_runs": win_by_runs,
            "win_by_wickets": win_by_wickets,
            "match_stage": match_stage,
            "is_playoff": is_playoff,
            "innings1_team": inn_summary[1].get("team"),
            "innings1_runs": inn_summary[1].get("runs"),
            "innings1_wickets": inn_summary[1].get("wickets"),
            "innings1_balls": inn_summary[1].get("legal_balls"),
            "innings2_team": inn_summary[2].get("team"),
            "innings2_runs": inn_summary[2].get("runs"),
            "innings2_wickets": inn_summary[2].get("wickets"),
            "innings2_balls": inn_summary[2].get("legal_balls"),
            "target_runs": inn_summary[2].get("target_runs"),
            "target_overs": inn_summary[2].get("target_overs"),
        })

    matches_df = pd.DataFrame(match_rows).sort_values(["date", "match_id"]).reset_index(drop=True)
    deliveries_df = pd.DataFrame(delivery_rows)
    super_overs_df = pd.DataFrame(super_over_rows)

    multi_alias_players = {
        pid: sorted(names) for pid, names in player_name_aliases.items() if len(names) > 1
    }

    validation = {
        "total_matches": int(len(matches_df)),
        "seasons": sorted(matches_df["season"].unique().tolist()),
        "season_count": int(matches_df["season"].nunique()),
        "regular_deliveries": int(len(deliveries_df)),
        "super_over_deliveries": int(len(super_overs_df)),
        "unique_standardized_teams": sorted(set(matches_df["team1"].dropna()).union(matches_df["team2"].dropna())),
        "unique_standardized_venues": int(matches_df["venue"].nunique()),
        "dls_matches": int(matches_df["is_dls"].sum()),
        "super_over_matches": int(matches_df["has_super_over"].sum()),
        "tie_matches": int((matches_df["outcome_result"] == "tie").sum()),
        "no_result_matches": int((matches_df["outcome_result"] == "no result").sum()),
        "wides_deliveries": int(deliveries_df["is_wide"].sum()),
        "noball_deliveries": int(deliveries_df["is_noball"].sum()),
        "negative_runs_count": int((deliveries_df["runs_total"] < 0).sum()),
        "null_batter_ids": int(deliveries_df["batter_id"].isna().sum()),
        "null_bowler_ids": int(deliveries_df["bowler_id"].isna().sum()),
        "duplicate_ball_keys": int(
            deliveries_df.duplicated(subset=["match_id", "innings", "over", "ball_seq_in_over"]).sum()
        ),
        "max_legal_balls_in_over": int(deliveries_df["legal_ball_in_over"].max()),
        "player_ids_with_multiple_raw_names_merged": len(multi_alias_players),
        "sample_merged_player_aliases": dict(list(multi_alias_players.items())[:10]),
    }

    matches_df.to_csv(PROCESSED_DIR / "ipl_matches_clean.csv", index=False)
    deliveries_df.to_csv(PROCESSED_DIR / "ipl_deliveries_clean.csv", index=False)
    super_overs_df.to_csv(PROCESSED_DIR / "ipl_super_overs.csv", index=False)
    with open(PROCESSED_DIR / "data_validation_report.json", "w", encoding="utf-8") as f:
        json.dump(validation, f, indent=2)

    return matches_df, deliveries_df, super_overs_df, validation


if __name__ == "__main__":
    _, _, _, val = process_all_matches()
    print(json.dumps(val, indent=2))
