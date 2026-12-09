"""
Phase 9: Power BI Data Model Export
Builds clean star-schema CSV tables in dashboard/pbi_data/ supporting all 7 pages
and slicers (Season, Team, Player, Venue, Phase).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from phase8_advanced import classify_bowling_style

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
META_CSV = ROOT / "data" / "raw" / "player_meta.csv"
PBI_DIR = ROOT / "dashboard" / "pbi_data"
PBI_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    matches = pd.read_csv(PROCESSED / "ipl_matches_clean.csv")
    df = pd.read_csv(PROCESSED / "ipl_with_win_prob.csv")
    meta = pd.read_csv(META_CSV, dtype=str).fillna("")
    bat_cl = pd.read_csv(PROCESSED / "cluster_batters.csv")
    bowl_cl = pd.read_csv(PROCESSED / "cluster_bowlers.csv")

    style_map = dict(zip(meta["cricsheet_id"], meta["bowling_style"]))
    df["bowling_style_raw"] = df["bowler_id"].map(style_map).fillna("")
    df["bowling_category"] = df["bowling_style_raw"].apply(classify_bowling_style)
    df["pressure_regime"] = np.where(df["pressure_index"] >= 50.0, "High/Extreme", "Low/Medium")

    # 1. dim_matches
    m_pi = (
        df.groupby("match_id", as_index=False)
        .agg(
            avg_pressure_index=("pressure_index", "mean"),
            max_pressure_index=("pressure_index", "max"),
            hp_deliveries=("pressure_index", lambda s: int((s >= 50.0).sum())),
            total_deliveries=("pressure_index", "size"),
        )
    )
    dim_matches = matches.merge(m_pi, on="match_id", how="left")
    dim_matches["avg_pressure_index"] = dim_matches["avg_pressure_index"].round(2)
    dim_matches.to_csv(PBI_DIR / "dim_matches.csv", index=False)

    # 2. dim_players
    all_pids = sorted(set(df["batter_id"].dropna()).union(set(df["bowler_id"].dropna())))
    bat_name_map = dict(zip(df["batter_id"], df["batter"]))
    bowl_name_map = dict(zip(df["bowler_id"], df["bowler"]))
    bat_arch_map = dict(zip(bat_cl["batter_id"], bat_cl["archetype"]))
    bowl_arch_map = dict(zip(bowl_cl["bowler_id"], bowl_cl["archetype"]))
    bat_hand_map = dict(zip(meta["cricsheet_id"], meta["batting_style"]))

    p_rows = []
    for pid in all_pids:
        pname = bat_name_map.get(pid) or bowl_name_map.get(pid) or pid
        b_style = style_map.get(pid, "")
        p_rows.append({
            "player_id": pid,
            "player_name": pname,
            "batting_style": bat_hand_map.get(pid, ""),
            "bowling_style": b_style,
            "bowling_category": classify_bowling_style(b_style),
            "batter_archetype": bat_arch_map.get(pid, "Below Min Balls"),
            "bowler_archetype": bowl_arch_map.get(pid, "Below Min Balls"),
        })
    dim_players = pd.DataFrame(p_rows)
    dim_players.to_csv(PBI_DIR / "dim_players.csv", index=False)

    # 3. fact_batter_situational (aggregated by season, batting_team, venue, phase, pressure_regime, bowling_category, batter)
    df["is_batter_dismissed"] = (df["player_out_id"] == df["batter_id"]).astype(int)
    fact_bat = (
        df.groupby(
            ["season", "batting_team", "venue", "phase", "pressure_regime", "bowling_category", "batter_id", "batter"],
            as_index=False,
        )
        .agg(
            runs=("runs_batter", "sum"),
            balls=("is_batter_ball", "sum"),
            outs=("is_batter_dismissed", "sum"),
            dots=("is_batter_dot", "sum"),
            fours=("is_four", "sum"),
            sixes=("is_six", "sum"),
            boundaries=("is_boundary", "sum"),
            sum_pi=("pressure_index", "sum"),
            deliveries=("pressure_index", "size"),
        )
        .rename(columns={"batting_team": "team", "batter_id": "player_id", "batter": "player_name"})
    )
    fact_bat.to_csv(PBI_DIR / "fact_batter_situational.csv", index=False)

    # 4. fact_bowler_situational
    fact_bowl = (
        df.groupby(
            ["season", "bowling_team", "venue", "phase", "pressure_regime", "bowling_category", "bowler_id", "bowler"],
            as_index=False,
        )
        .agg(
            runs_conceded=("runs_bowler_conceded", "sum"),
            legal_balls=("is_legal_ball", "sum"),
            wickets=("is_bowler_wicket", "sum"),
            dots=("is_dot_ball", "sum"),
            boundaries=("is_boundary", "sum"),
            sum_pi=("pressure_index", "sum"),
            deliveries=("pressure_index", "size"),
        )
        .rename(columns={"bowling_team": "team", "bowler_id": "player_id", "bowler": "player_name"})
    )
    fact_bowl.to_csv(PBI_DIR / "fact_bowler_situational.csv", index=False)

    # 5. Career Clutch + Clusters Summary Tables (ready-made for Scatter & Ranking visuals)
    bat_cl.to_csv(PBI_DIR / "summary_batter_clutch_clusters.csv", index=False)
    bowl_cl.to_csv(PBI_DIR / "summary_bowler_clutch_clusters.csv", index=False)

    # 6. Top 50 thrilling matches ball-by-ball for Match Turning Points page
    valid = df[df["team2_win_prob"].notna()].copy()
    valid = valid.sort_values(["match_id", "innings", "over", "ball_seq_in_over"]).reset_index(drop=True)
    valid["match_ball_idx"] = valid.groupby("match_id").cumcount() + 1
    valid["prev_wp"] = valid.groupby("match_id")["team2_win_prob"].shift(1)
    valid["wp_swing"] = (valid["team2_win_prob"] - valid["prev_wp"]).fillna(0.0)
    valid["abs_wp_swing"] = valid["wp_swing"].abs()

    top50_ids = (
        valid[valid["innings"] == 2]
        .groupby("match_id")["abs_wp_swing"]
        .sum()
        .nlargest(50)
        .index
    )
    tp_cols = [
        "match_id", "date", "season", "venue", "match_stage", "innings", "phase",
        "over_display", "legal_ball_in_over", "match_ball_idx",
        "batting_team", "bowling_team", "batter", "bowler",
        "runs_so_far", "wickets_lost_so_far", "target_runs",
        "runs_total", "is_wicket", "wicket_kind",
        "pressure_index", "pressure_label", "team2_win_prob", "wp_swing", "abs_wp_swing",
    ]
    valid[valid["match_id"].isin(top50_ids)][tp_cols].to_csv(PBI_DIR / "fact_turning_points_top50.csv", index=False)

    # 7. Overview phase/season/pressure rollup
    ov = (
        df.groupby(["season", "innings", "phase", "pressure_label"], as_index=False)
        .agg(
            deliveries=("runs_total", "size"),
            legal_balls=("is_legal_ball", "sum"),
            runs=("runs_total", "sum"),
            wickets=("is_wicket", "sum"),
            dots=("is_dot_ball", "sum"),
            mean_pi=("pressure_index", "mean"),
        )
    )
    ov["mean_pi"] = ov["mean_pi"].round(2)
    ov.to_csv(PBI_DIR / "fact_overview_rollups.csv", index=False)

    print("Exported Power BI CSVs to:", PBI_DIR)
    for p in sorted(PBI_DIR.glob("*.csv")):
        print(f"  {p.name:38s} | {p.stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    main()
