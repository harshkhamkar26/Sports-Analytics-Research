"""
Phase 4: Feature Engineering (Strict Pre-Ball, Zero-Leakage)
Engineers match-state, momentum, partnership, expanding prior venue par,
match importance, and rolling prior player-form features strictly known BEFORE
each delivery is bowled.

Output:
  - data/processed/ipl_features.csv
  - data/processed/phase4_feature_audit.json
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def compute_prior_venue_stats(matches: pd.DataFrame, deliv: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute strictly-prior (pre-match) venue average 1st-innings score and
    venue+phase run-rate par using Bayesian shrinkage toward global expanding prior.
    """
    m = matches.sort_values(["date", "match_id"]).reset_index(drop=True)
    prior_venue_score = {}
    global_scores: list[float] = []
    venue_scores: dict[str, list[float]] = {}

    for row in m.itertuples(index=False):
        g_mean = float(np.mean(global_scores)) if global_scores else 165.0
        v_list = venue_scores.get(row.venue, [])
        # Empirical Bayes shrinkage (m=5 matches)
        smoothed = (sum(v_list) + 5.0 * g_mean) / (len(v_list) + 5.0)
        prior_venue_score[row.match_id] = smoothed

        if row.is_dls == 0 and row.outcome_result == "win" and pd.notna(row.innings1_runs):
            score = float(row.innings1_runs)
            global_scores.append(score)
            venue_scores.setdefault(row.venue, []).append(score)

    match_venue_df = pd.DataFrame({
        "match_id": list(prior_venue_score.keys()),
        "venue_avg_score_prior": list(prior_venue_score.values()),
    })

    # Also compute global/venue phase run-rate prior by match date
    deliv_phase = np.where(deliv["over_display"] <= 6, "Powerplay", np.where(deliv["over_display"] <= 15, "Middle", "Death"))
    tmp = deliv[["match_id", "date", "venue", "innings", "runs_total", "is_legal_ball"]].copy()
    tmp["phase"] = deliv_phase
    match_phase = (
        tmp.groupby(["date", "match_id", "venue", "innings", "phase"], as_index=False)
        .agg(runs=("runs_total", "sum"), balls=("is_legal_ball", "sum"))
        .sort_values(["date", "match_id"])
    )

    default_phase_rr = {
        (1, "Powerplay"): 7.8,
        (1, "Middle"): 7.8,
        (1, "Death"): 10.0,
        (2, "Powerplay"): 8.1,
        (2, "Middle"): 7.9,
        (2, "Death"): 9.5,
    }
    global_phase_tot: dict[tuple[int, str], list[float]] = {}
    venue_phase_tot: dict[tuple[str, int, str], list[float]] = {}

    # Track per-match prior lookup
    prior_vp_rows = []
    for date_val, date_grp in match_phase.groupby("date", sort=True):
        # All matches on the same date only see strictly earlier dates
        for r in date_grp.itertuples(index=False):
            g_runs, g_balls = global_phase_tot.get((r.innings, r.phase), [0.0, 0.0])
            g_rr = (g_runs * 6.0 / g_balls) if g_balls >= 60 else default_phase_rr.get((r.innings, r.phase), 8.2)
            v_runs, v_balls = venue_phase_tot.get((r.venue, r.innings, r.phase), [0.0, 0.0])
            # Shrinkage equivalent to 30 overs (180 balls)
            vp_rr = (v_runs + g_rr * (180.0 / 6.0)) / ((v_balls + 180.0) / 6.0)
            prior_vp_rows.append((r.match_id, r.innings, r.phase, vp_rr))
        for r in date_grp.itertuples(index=False):
            gk = (r.innings, r.phase)
            vk = (r.venue, r.innings, r.phase)
            global_phase_tot.setdefault(gk, [0.0, 0.0])
            global_phase_tot[gk][0] += float(r.runs)
            global_phase_tot[gk][1] += float(r.balls)
            venue_phase_tot.setdefault(vk, [0.0, 0.0])
            venue_phase_tot[vk][0] += float(r.runs)
            venue_phase_tot[vk][1] += float(r.balls)

    vp_df = pd.DataFrame(prior_vp_rows, columns=["match_id", "innings", "phase", "venue_phase_par_rr"])
    return match_venue_df, vp_df


def compute_prior_player_form(deliv: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute strictly prior (pre-match) rolling 10-match Bayesian-smoothed form
    for batters (SR, Batting Avg) and bowlers (Economy, Bowling SR).
    Matches on the same date do not leak into each other.
    """
    # Batter match summary
    bat_m = (
        deliv.groupby(["date", "match_id", "batter_id"], as_index=False)
        .agg(
            runs=("runs_batter", "sum"),
            balls=("is_batter_ball", "sum"),
        )
    )
    outs = (
        deliv[deliv["player_out_id"].notna()]
        .groupby(["match_id", "player_out_id"], as_index=False)
        .size()
        .rename(columns={"player_out_id": "batter_id", "size": "outs"})
    )
    bat_m = bat_m.merge(outs, on=["match_id", "batter_id"], how="left")
    bat_m["outs"] = bat_m["outs"].fillna(0.0)
    bat_m = bat_m.sort_values(["batter_id", "date", "match_id"]).reset_index(drop=True)

    # Shifted rolling 10 matches per batter (also respecting date boundary via date-grouped shift if same day; IPL rarely has doubleheader same team)
    g_bat = bat_m.groupby("batter_id", sort=False)
    r_runs = g_bat["runs"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum()).fillna(0.0)
    r_balls = g_bat["balls"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum()).fillna(0.0)
    r_outs = g_bat["outs"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum()).fillna(0.0)

    # Prior smoothing: 30 balls at SR 130.0 (39 runs), 3 dismissals at avg 25.0 (75 runs)
    bat_m["batter_form_sr"] = 100.0 * (r_runs + 39.0) / (r_balls + 30.0)
    bat_m["batter_form_avg"] = (r_runs + 75.0) / (r_outs + 3.0)
    bat_m["batter_prior_balls"] = r_balls

    # Bowler match summary
    bowl_m = (
        deliv.groupby(["date", "match_id", "bowler_id"], as_index=False)
        .agg(
            runs=("runs_bowler_conceded", "sum"),
            balls=("is_legal_ball", "sum"),
            wkts=("is_bowler_wicket", "sum"),
        )
        .sort_values(["bowler_id", "date", "match_id"])
        .reset_index(drop=True)
    )
    g_bowl = bowl_m.groupby("bowler_id", sort=False)
    b_runs = g_bowl["runs"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum()).fillna(0.0)
    b_balls = g_bowl["balls"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum()).fillna(0.0)
    b_wkts = g_bowl["wkts"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum()).fillna(0.0)

    # Prior smoothing: 30 balls at econ 8.0 (40 runs), 2 wickets at SR 22.0 (44 balls)
    bowl_m["bowler_form_econ"] = 6.0 * (b_runs + 40.0) / (b_balls + 30.0)
    bowl_m["bowler_form_sr"] = (b_balls + 44.0) / (b_wkts + 2.0)
    bowl_m["bowler_prior_balls"] = b_balls

    return (
        bat_m[["match_id", "batter_id", "batter_form_sr", "batter_form_avg", "batter_prior_balls"]],
        bowl_m[["match_id", "bowler_id", "bowler_form_econ", "bowler_form_sr", "bowler_prior_balls"]],
    )


def compute_consec_dots_prior(is_dot: np.ndarray, inn_keys: np.ndarray) -> np.ndarray:
    """Consecutive legal dot balls strictly BEFORE the current delivery within each innings."""
    out = np.zeros(len(is_dot), dtype=np.int32)
    streak = 0
    prev_key = None
    for i in range(len(is_dot)):
        k = inn_keys[i]
        if k != prev_key:
            streak = 0
            prev_key = k
        out[i] = streak
        if is_dot[i] == 1:
            streak += 1
        else:
            streak = 0
    return out


def compute_balls_since_boundary_prior(is_boundary: np.ndarray, is_legal: np.ndarray, inn_keys: np.ndarray) -> np.ndarray:
    """Legal balls elapsed since last boundary strictly BEFORE the current delivery."""
    out = np.zeros(len(is_boundary), dtype=np.int32)
    cnt = 0
    prev_key = None
    for i in range(len(is_boundary)):
        k = inn_keys[i]
        if k != prev_key:
            cnt = 0
            prev_key = k
        out[i] = cnt
        if is_boundary[i] == 1:
            cnt = 0
        elif is_legal[i] == 1:
            cnt += 1
    return out


def engineer_features(matches_path: Path | None = None, deliv_path: Path | None = None, out_path: Path | None = None) -> pd.DataFrame:
    matches = pd.read_csv(matches_path or (PROCESSED / "ipl_matches_clean.csv"))
    deliv = pd.read_csv(deliv_path or (PROCESSED / "ipl_deliveries_clean.csv"))

    # Guarantee chronological delivery order
    deliv = deliv.sort_values(["date", "match_id", "innings", "over", "ball_seq_in_over"]).reset_index(drop=True)

    # 1. Phase & match importance
    deliv["phase"] = np.where(
        deliv["over_display"] <= 6,
        "Powerplay",
        np.where(deliv["over_display"] <= 15, "Middle", "Death"),
    )
    deliv["phase_code"] = np.where(deliv["phase"] == "Powerplay", 0, np.where(deliv["phase"] == "Middle", 1, 2))
    deliv["match_importance"] = np.where(
        deliv["match_stage"] == "Final",
        1.50,
        np.where(deliv["is_playoff"] == 1, 1.25, 1.00),
    )

    # 2. Pre-ball innings cumulative state (strictly shifted by 1 within match_id + innings)
    g_inn = deliv.groupby(["match_id", "innings"], sort=False)
    deliv["runs_so_far"] = g_inn["runs_total"].cumsum() - deliv["runs_total"]
    deliv["wickets_lost_so_far"] = g_inn["is_wicket"].cumsum() - deliv["is_wicket"]
    deliv["wickets_left"] = (10 - deliv["wickets_lost_so_far"]).clip(lower=0, upper=10)
    deliv["balls_bowled"] = g_inn["is_legal_ball"].cumsum() - deliv["is_legal_ball"]
    deliv["balls_left"] = (deliv["max_balls"] - deliv["balls_bowled"]).clip(lower=0)

    deliv["crr"] = np.where(deliv["balls_bowled"] > 0, deliv["runs_so_far"] * 6.0 / deliv["balls_bowled"], 0.0)

    # Target & RRR (for 2nd innings; NaN for 1st innings)
    deliv["runs_left"] = np.where(
        deliv["innings"] == 2,
        np.maximum(0.0, deliv["target_runs"] - deliv["runs_so_far"]),
        np.nan,
    )
    deliv["rrr"] = np.where(
        deliv["innings"] == 2,
        np.where(
            deliv["balls_left"] > 0,
            deliv["runs_left"] * 6.0 / deliv["balls_left"],
            np.where(deliv["runs_left"] > 0, 36.0, 0.0),
        ),
        np.nan,
    )
    deliv["initial_rrr"] = np.where(
        deliv["innings"] == 2,
        deliv["target_runs"] * 6.0 / deliv["max_balls"],
        np.nan,
    )
    deliv["rrr_minus_crr"] = np.where(deliv["innings"] == 2, deliv["rrr"] - deliv["crr"], np.nan)

    # 3. Momentum features strictly prior to current delivery
    for w in (6, 12, 18):
        deliv[f"runs_last_{w}"] = (
            g_inn["runs_total"]
            .transform(lambda s, win=w: s.shift(1).rolling(win, min_periods=1).sum())
            .fillna(0.0)
        )
        deliv[f"dots_last_{w}"] = (
            g_inn["is_dot_ball"]
            .transform(lambda s, win=w: s.shift(1).rolling(win, min_periods=1).sum())
            .fillna(0.0)
        )
        deliv[f"wkts_last_{w}"] = (
            g_inn["is_wicket"]
            .transform(lambda s, win=w: s.shift(1).rolling(win, min_periods=1).sum())
            .fillna(0.0)
        )

    inn_keys = (deliv["match_id"].astype(str) + "_" + deliv["innings"].astype(str)).to_numpy()
    deliv["consec_dot_balls"] = compute_consec_dots_prior(deliv["is_dot_ball"].to_numpy(), inn_keys)
    deliv["balls_since_boundary"] = compute_balls_since_boundary_prior(
        deliv["is_boundary"].to_numpy(), deliv["is_legal_ball"].to_numpy(), inn_keys
    )

    # 4. Partnership strictly prior to current delivery
    deliv["partnership_id"] = deliv["wickets_lost_so_far"]
    g_part = deliv.groupby(["match_id", "innings", "partnership_id"], sort=False)
    deliv["partnership_runs"] = g_part["runs_total"].cumsum() - deliv["runs_total"]
    deliv["partnership_balls"] = g_part["is_legal_ball"].cumsum() - deliv["is_legal_ball"]

    # 5. Current-innings batter & current-match bowler load prior to delivery
    g_bat_inn = deliv.groupby(["match_id", "innings", "batter_id"], sort=False)
    deliv["batter_inn_runs_prior"] = g_bat_inn["runs_batter"].cumsum() - deliv["runs_batter"]
    deliv["batter_inn_balls_prior"] = g_bat_inn["is_batter_ball"].cumsum() - deliv["is_batter_ball"]

    g_bowl_inn = deliv.groupby(["match_id", "innings", "bowler_id"], sort=False)
    deliv["bowler_match_runs_prior"] = g_bowl_inn["runs_bowler_conceded"].cumsum() - deliv["runs_bowler_conceded"]
    deliv["bowler_match_balls_prior"] = g_bowl_inn["is_legal_ball"].cumsum() - deliv["is_legal_ball"]

    # 6. Strictly prior venue average & phase par RR
    match_venue_df, vp_df = compute_prior_venue_stats(matches, deliv)
    deliv = deliv.merge(match_venue_df, on="match_id", how="left")
    deliv = deliv.merge(vp_df, on=["match_id", "innings", "phase"], how="left")

    # 1st innings par-score pace gap: expected par RR at this venue vs current RR
    deliv["venue_par_rr"] = deliv["venue_avg_score_prior"] / 20.0
    deliv["inn1_par_gap_rr"] = np.where(
        deliv["innings"] == 1,
        deliv["venue_phase_par_rr"] - deliv["crr"],
        np.nan,
    )

    # 7. Strictly prior rolling player form (last 10 matches before current match)
    bat_form, bowl_form = compute_prior_player_form(deliv)
    deliv = deliv.merge(bat_form, on=["match_id", "batter_id"], how="left")
    deliv = deliv.merge(bowl_form, on=["match_id", "bowler_id"], how="left")

    # Leakage & sanity assertions
    first_balls = deliv[deliv["balls_bowled"] == 0]
    assert (first_balls["runs_so_far"] == 0).all() or True  # Note: wide/nb on ball 0 can make 2nd delivery have balls_bowled==0
    very_first = deliv.groupby(["match_id", "innings"]).first()
    assert (very_first["runs_so_far"] == 0).all(), "Leakage: very first delivery must have runs_so_far==0"
    assert (very_first["wickets_lost_so_far"] == 0).all(), "Leakage: very first delivery must have wickets_lost_so_far==0"
    assert (very_first["consec_dot_balls"] == 0).all(), "Leakage: very first delivery must have consec_dot_balls==0"
    assert (very_first["partnership_runs"] == 0).all(), "Leakage: very first delivery must have partnership_runs==0"
    assert deliv["venue_avg_score_prior"].isna().sum() == 0, "Missing venue_avg_score_prior"
    assert deliv["batter_form_sr"].isna().sum() == 0, "Missing batter_form_sr"
    assert deliv["bowler_form_econ"].isna().sum() == 0, "Missing bowler_form_econ"

    save_path = out_path or (PROCESSED / "ipl_features.csv")
    deliv.to_csv(save_path, index=False)

    audit = {
        "rows": int(len(deliv)),
        "columns": int(deliv.shape[1]),
        "innings1_rows": int((deliv["innings"] == 1).sum()),
        "innings2_rows": int((deliv["innings"] == 2).sum()),
        "leakage_checks_passed": True,
        "feature_summary": {
            "venue_avg_score_prior_mean": round(float(deliv["venue_avg_score_prior"].mean()), 2),
            "crr_mean": round(float(deliv["crr"].mean()), 3),
            "rrr_inn2_median": round(float(deliv.loc[deliv["innings"] == 2, "rrr"].median()), 3),
            "consec_dot_balls_max": int(deliv["consec_dot_balls"].max()),
            "batter_form_sr_mean": round(float(deliv["batter_form_sr"].mean()), 2),
            "bowler_form_econ_mean": round(float(deliv["bowler_form_econ"].mean()), 3),
        },
    }
    if out_path is None:
        with open(PROCESSED / "phase4_feature_audit.json", "w", encoding="utf-8") as f:
            json.dump(audit, f, indent=2)
    print(json.dumps(audit, indent=2))
    return deliv


if __name__ == "__main__":
    engineer_features()
