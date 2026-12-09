"""
Phase 10: Interactive Streamlit App
Pressure-Based IPL Performance Analytics & Live Win Probability Simulator
"""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
PBI_DIR = ROOT / "dashboard" / "pbi_data"
MODELS_DIR = ROOT / "models"

st.set_page_config(
    page_title="IPL Pressure Analytics & Win Probability",
    page_icon="🏏",
    layout="wide",
)


@st.cache_resource
def load_models():
    art1 = joblib.load(MODELS_DIR / "win_prob_inn1.joblib")
    art2 = joblib.load(MODELS_DIR / "win_prob_inn2.joblib")
    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    return art1, art2, meta


@st.cache_data
def load_tables():
    bat = pd.read_csv(PROCESSED / "cluster_batters.csv")
    bowl = pd.read_csv(PROCESSED / "cluster_bowlers.csv")
    venues = pd.read_csv(PROCESSED / "eda_by_venue.csv")
    tp = pd.read_csv(PBI_DIR / "fact_turning_points_top50.csv")
    matchups = pd.read_csv(PROCESSED / "matchup_batter_pace_spin.csv")
    model_cmp = pd.read_csv(PROCESSED / "model_comparison.csv")
    cross_league = pd.read_csv(PROCESSED / "cross_league_ipl_vs_bbl.csv")
    return bat, bowl, venues, tp, matchups, model_cmp, cross_league


def compute_live_pressure_and_features(
    innings: int,
    balls_bowled: int,
    runs_so_far: int,
    wickets_lost: int,
    target_runs: int,
    venue_avg_score: float,
    runs_last_6: int,
    runs_last_12: int,
    dots_last_12: int,
    wkts_last_12: int,
    consec_dots: int,
    balls_since_boundary: int,
    partnership_runs: int,
    partnership_balls: int,
    batter_form_sr: float,
    batter_form_avg: float,
    bowler_form_econ: float,
    bowler_form_sr: float,
    match_importance: float,
) -> tuple[float, str, dict[str, float], dict[str, float]]:
    max_b = 120.0
    balls_left = max(0.0, max_b - balls_bowled)
    wickets_left = max(0, 10 - wickets_lost)
    crr = (runs_so_far * 6.0 / balls_bowled) if balls_bowled > 0 else 0.0
    phase_code = 0 if balls_bowled < 36 else (1 if balls_bowled < 90 else 2)

    # Approximate venue phase par RR scaled from venue average
    base_phase_mult = {0: 0.96, 1: 0.96, 2: 1.24}[phase_code]
    venue_phase_par_rr = (venue_avg_score / 20.0) * base_phase_mult
    inn1_par_gap_rr = venue_phase_par_rr - crr

    runs_left = max(0.0, target_runs - runs_so_far) if innings == 2 else 0.0
    rrr = (runs_left * 6.0 / balls_left) if (innings == 2 and balls_left > 0) else (36.0 if runs_left > 0 else 0.0)
    initial_rrr = (target_runs * 6.0 / max_b) if innings == 2 else 0.0
    rrr_minus_crr = (rrr - crr) if innings == 2 else 0.0

    frac_elapsed = min(1.0, max(0.0, balls_bowled / max_b))
    imp_norm = min(1.0, max(0.0, (match_importance - 1.0) / 0.5))

    if innings == 1:
        pace_gap = (venue_phase_par_rr - crr) if balls_bowled >= 6 else 0.0
        c_pace = float(np.clip((pace_gap + 1.5) / 5.5, 0.0, 1.0))
        shock = float(np.clip((wickets_lost - 4.5 * frac_elapsed) / 3.5, 0.0, 1.0))
        c_wkts = float(np.clip(0.60 * (wickets_lost / 8.0) + 0.40 * shock, 0.0, 1.0))
        c_mom = float(np.clip(0.50 * min(1.0, dots_last_12 / 8.0) + 0.50 * min(1.0, consec_dots / 4.0), 0.0, 1.0))
        c_stage = float(np.clip(0.70 * frac_elapsed + 0.30 * imp_norm, 0.0, 1.0))
        pi = 100.0 * (0.35 * c_pace + 0.30 * c_wkts + 0.20 * c_mom + 0.15 * c_stage)
    else:
        c_abs = float(np.clip((rrr - 5.5) / 9.5, 0.0, 1.0))
        c_gap = float(np.clip((rrr_minus_crr + 1.5) / 9.0, 0.0, 1.0))
        c_pace = 0.0 if runs_left <= 0 else (0.55 * c_abs + 0.45 * c_gap)
        shock = float(np.clip((wickets_lost - 5.0 * frac_elapsed) / 3.5, 0.0, 1.0))
        c_wkts = float(np.clip(0.65 * (wickets_lost / 8.0) + 0.35 * shock, 0.0, 1.0))
        c_mom = float(np.clip(0.50 * min(1.0, dots_last_12 / 8.0) + 0.50 * min(1.0, consec_dots / 4.0), 0.0, 1.0))
        c_stage = float(np.clip(0.70 * (1.0 - balls_left / max_b) + 0.30 * imp_norm, 0.0, 1.0))
        pi = 100.0 * (0.40 * c_pace + 0.30 * c_wkts + 0.15 * c_mom + 0.15 * c_stage)

    pi = float(np.clip(pi, 0.0, 100.0))
    if pi < 25:
        lbl = "Low"
    elif pi < 50:
        lbl = "Medium"
    elif pi < 75:
        lbl = "High"
    else:
        lbl = "Extreme"

    comps = {
        "Pace / RRR": round(c_pace * 100, 1),
        "Wickets Lost": round(c_wkts * 100, 1),
        "Dot-Ball Squeeze": round(c_mom * 100, 1),
        "Stage & Importance": round(c_stage * 100, 1),
    }
    feat_dict = {
        "balls_bowled": float(balls_bowled),
        "balls_left": float(balls_left),
        "runs_so_far": float(runs_so_far),
        "runs_left": float(runs_left),
        "target_runs": float(target_runs),
        "wickets_lost_so_far": float(wickets_lost),
        "wickets_left": float(wickets_left),
        "crr": float(crr),
        "rrr": float(rrr),
        "initial_rrr": float(initial_rrr),
        "rrr_minus_crr": float(rrr_minus_crr),
        "venue_avg_score_prior": float(venue_avg_score),
        "venue_phase_par_rr": float(venue_phase_par_rr),
        "inn1_par_gap_rr": float(inn1_par_gap_rr),
        "phase_code": float(phase_code),
        "runs_last_6": float(runs_last_6),
        "runs_last_12": float(runs_last_12),
        "dots_last_12": float(dots_last_12),
        "wkts_last_12": float(wkts_last_12),
        "consec_dot_balls": float(consec_dots),
        "balls_since_boundary": float(balls_since_boundary),
        "partnership_runs": float(partnership_runs),
        "partnership_balls": float(partnership_balls),
        "batter_form_sr": float(batter_form_sr),
        "batter_form_avg": float(batter_form_avg),
        "bowler_form_econ": float(bowler_form_econ),
        "bowler_form_sr": float(bowler_form_sr),
        "match_importance": float(match_importance),
        "pressure_index": float(pi),
    }
    return round(pi, 2), lbl, comps, feat_dict


def predict_win_prob(art1, art2, innings: int, feat_dict: dict[str, float]) -> float:
    art = art1 if innings == 1 else art2
    X = np.array([[feat_dict[f] for f in art["features"]]], dtype=float)
    prob = float(art["model"].predict_proba(X)[0, 1])
    if innings == 2 and feat_dict["runs_left"] <= 0:
        return 1.0
    if innings == 2 and feat_dict["balls_left"] <= 0 and feat_dict["runs_left"] > 0:
        return 0.0
    return float(np.clip(prob, 0.001, 0.999))


def main():
    art1, art2, meta = load_models()
    bat_df, bowl_df, venue_df, tp_df, matchup_df, model_cmp, cross_df = load_tables()

    st.title("🏏 Pressure-Based IPL Performance Analytics")
    st.caption(
        "Situational Match-Pressure Index (0–100) + Calibrated Win Probability Simulator | "
        "Data: Cricsheet IPL (ODC-By, 2008–2026) | Note: Measures observable scoreboard pressure, not player psychology."
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 Live Pressure & Win Prob Simulator",
        "🔥 Clutch Players & Clusters",
        "📈 Match Turning Points",
        "🧪 Model & Cross-League (IPL vs BBL)",
    ])

    with tab1:
        st.subheader("Enter Live Match Situation")
        c1, c2, c3 = st.columns(3)
        with c1:
            innings = st.radio("Innings", [2, 1], format_func=lambda x: f"{x}{'st' if x==1 else 'nd'} Innings ({'Setting Target' if x==1 else 'Chasing'})", horizontal=True)
            overs_completed = st.slider("Completed Overs", 0, 19, 15)
            balls_in_over = st.slider("Legal Balls in Current Over", 0, 5, 2)
            balls_bowled = overs_completed * 6 + balls_in_over
            runs_so_far = st.number_input("Current Score (Runs)", min_value=0, max_value=320, value=138)
            wickets_lost = st.slider("Wickets Lost", 0, 9, 4)

        with c2:
            target_runs = st.number_input("Target Runs (2nd Innings)", min_value=1, max_value=350, value=185, disabled=(innings == 1))
            venue_list = venue_df.sort_values("total_matches", ascending=False)["venue"].tolist()
            selected_venue = st.selectbox("Venue (Sets Historical Par)", venue_list, index=0)
            v_score = venue_df.loc[venue_df["venue"] == selected_venue, "avg_1st_inn_score"].iloc[0]
            venue_avg = float(v_score) if pd.notna(v_score) else 170.0
            stage_map = {"League Match (1.00)": 1.0, "Playoff / Qualifier (1.25)": 1.25, "IPL Final (1.50)": 1.5}
            stage_lbl = st.selectbox("Match Importance", list(stage_map.keys()), index=0)
            match_imp = stage_map[stage_lbl]

        with c3:
            dots_last_12 = st.slider("Dot Balls in Last 12 Deliveries", 0, 12, 6)
            consec_dots = st.slider("Consecutive Dot Balls Before This Ball", 0, 10, 2)
            runs_last_12 = st.slider("Runs in Last 12 Deliveries", 0, 55, 11)
            wkts_last_12 = st.slider("Wickets in Last 12 Deliveries", 0, 5, 1)
            partnership_runs = st.number_input("Current Partnership Runs", 0, 250, 24)
            partnership_balls = st.number_input("Current Partnership Balls", 0, 120, 18)

        with st.expander("Optional: Batter & Bowler Recent 10-Match Form"):
            f1, f2, f3, f4 = st.columns(4)
            batter_sr = f1.number_input("Batter Form SR", 60.0, 240.0, 138.0)
            batter_avg = f2.number_input("Batter Form Avg", 5.0, 90.0, 31.0)
            bowler_econ = f3.number_input("Bowler Form Econ", 4.0, 15.0, 8.1)
            bowler_sr = f4.number_input("Bowler Form SR (balls/wkt)", 8.0, 60.0, 20.0)
            balls_since_bnd = st.slider("Balls Since Last Boundary", 0, 40, 8)
            runs_last_6 = st.slider("Runs in Last 6 Deliveries", 0, 36, min(runs_last_12, 6))

        pi, pi_lbl, comps, feat_dict = compute_live_pressure_and_features(
            innings=innings,
            balls_bowled=balls_bowled,
            runs_so_far=int(runs_so_far),
            wickets_lost=int(wickets_lost),
            target_runs=int(target_runs),
            venue_avg_score=venue_avg,
            runs_last_6=int(runs_last_6),
            runs_last_12=int(runs_last_12),
            dots_last_12=int(dots_last_12),
            wkts_last_12=int(wkts_last_12),
            consec_dots=int(consec_dots),
            balls_since_boundary=int(balls_since_bnd),
            partnership_runs=int(partnership_runs),
            partnership_balls=int(partnership_balls),
            batter_form_sr=float(batter_sr),
            batter_form_avg=float(batter_avg),
            bowler_form_econ=float(bowler_econ),
            bowler_form_sr=float(bowler_sr),
            match_importance=match_imp,
        )
        win_prob = predict_win_prob(art1, art2, innings, feat_dict)

        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Match Pressure Index", f"{pi:.1f} / 100", delta=pi_lbl)
        m2.metric("Batting Team Win Prob", f"{win_prob * 100:.1f}%")
        m3.metric("Bowling Team Win Prob", f"{(1 - win_prob) * 100:.1f}%")
        if innings == 2:
            m4.metric("Required vs Current RR", f"{feat_dict['rrr']:.2f} vs {feat_dict['crr']:.2f}", delta=f"{int(feat_dict['runs_left'])} off {int(feat_dict['balls_left'])}b")
        else:
            m4.metric("Current RR vs Venue Par", f"{feat_dict['crr']:.2f} vs {feat_dict['venue_phase_par_rr']:.2f}", delta=f"Par 1st Inn: {venue_avg:.0f}")

        st.subheader("Pressure Component Breakdown (0–100 Sub-Scores)")
        comp_df = pd.DataFrame({"Component": list(comps.keys()), "Stress (0-100)": list(comps.values())})
        st.bar_chart(comp_df.set_index("Component"))

    with tab2:
        st.subheader("Player Clutch Leaderboards & K-Means Archetypes")
        role_choice = st.radio("Select Role", ["Batters", "Bowlers", "Pace vs Spin Matchups"], horizontal=True)
        if role_choice == "Batters":
            arch_filter = st.multiselect("Filter Archetype", sorted(bat_df["archetype"].unique()), default=sorted(bat_df["archetype"].unique()))
            sub = bat_df[bat_df["archetype"].isin(arch_filter)]
            st.dataframe(sub[["clutch_rank", "batter", "archetype", "total_balls", "low_sr", "high_sr", "sr_diff", "high_avg", "stability_score", "clutch_score"]].round(2), use_container_width=True)
        elif role_choice == "Bowlers":
            arch_filter = st.multiselect("Filter Archetype", sorted(bowl_df["archetype"].unique()), default=sorted(bowl_df["archetype"].unique()))
            sub = bowl_df[bowl_df["archetype"].isin(arch_filter)]
            st.dataframe(sub[["clutch_rank", "bowler", "archetype", "total_balls", "low_econ", "high_econ", "econ_diff", "high_dot_pct", "stability_score", "clutch_score"]].round(2), use_container_width=True)
        else:
            st.caption("Source: `mavaali/cricket-mcp` `player_meta.csv` joined by Cricsheet ID (99.26% legal-ball coverage), min 75 balls each under High/Extreme Pressure.")
            st.dataframe(matchup_df[["batter", "pace_balls", "pace_sr", "spin_balls", "spin_sr", "pace_minus_spin_sr"]].round(2), use_container_width=True)

    with tab3:
        st.subheader("Ball-by-Ball Match Turning Points (Top 50 Thrillers)")
        match_opts = (
            tp.groupby(["match_id", "date", "season", "venue"])
            .agg(teams=("batting_team", lambda s: " vs ".join(sorted(set(s)))))
            .reset_index()
            .sort_values("date", ascending=False)
        )
        match_opts["label"] = match_opts.apply(lambda r: f"{r['date']} | {r['teams']} ({r['venue']}) [ID {r['match_id']}]", axis=1)
        chosen_lbl = st.selectbox("Select Match", match_opts["label"].tolist())
        chosen_id = int(match_opts.loc[match_opts["label"] == chosen_lbl, "match_id"].iloc[0])
        m_sub = tp[tp["match_id"] == chosen_id].sort_values("match_ball_idx")

        fig, ax1 = plt.subplots(figsize=(12, 4.5))
        ax1.plot(m_sub["match_ball_idx"], m_sub["team2_win_prob"] * 100.0, color="#1f77b4", linewidth=2, label="Chasing Team Win Prob (%)")
        ax2 = ax1.twinx()
        ax2.plot(m_sub["match_ball_idx"], m_sub["pressure_index"], color="#dc2626", alpha=0.65, linewidth=1.4, label="Pressure Index (0-100)")
        wkts = m_sub[m_sub["is_wicket"] == 1]
        ax1.scatter(wkts["match_ball_idx"], wkts["team2_win_prob"] * 100.0, color="black", s=30, zorder=5, label="Wicket")
        ax1.set_ylim(0, 100)
        ax2.set_ylim(0, 100)
        ax1.set_xlabel("Delivery Number in Match")
        ax1.set_ylabel("Chasing Win Prob (%)")
        ax2.set_ylabel("Pressure Index (0–100)")
        ax1.legend(loc="upper left")
        ax2.legend(loc="upper right")
        st.pyplot(fig)

        st.markdown("**Top 10 Biggest Single-Ball Swings in Selected Match**")
        st.dataframe(
            m_sub.sort_values("abs_wp_swing", ascending=False)
            .head(10)[["innings", "over_display", "legal_ball_in_over", "batter", "bowler", "runs_total", "is_wicket", "pressure_index", "team2_win_prob", "wp_swing"]]
            .round(3),
            use_container_width=True,
        )

    with tab4:
        st.subheader("Held-Out Model Performance (2024–2026) & Cross-League BBL Check")
        st.markdown("**IPL Temporal Test Set (2024–2026, 213 matches):**")
        st.dataframe(model_cmp, use_container_width=True)
        st.markdown("**IPL vs. Big Bash League (BBL) Pressure Zone Comparison:**")
        st.dataframe(cross_df.round(2), use_container_width=True)


if __name__ == "__main__":
    main()
