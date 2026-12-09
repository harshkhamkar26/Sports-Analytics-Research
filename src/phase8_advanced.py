"""
Phase 8: Advanced Analytics
  8a. K-Means Player Clustering (Batters & Bowlers)
  8b. Pace vs Spin Matchups under Pressure (source: mavaali/cricket-mcp player_meta.csv)
  8c. Momentum: Consecutive Dot Balls -> Wicket Risk (Raw, Stratified Matched, & Logistic Regression)
  8d. Turning Points: Ball-by-Ball Win Probability & Pressure Curves
  8e. Cross-League Validation on Big Bash League (BBL, Cricsheet ODC-By)
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from phase2_data import BOWLER_WICKET_KINDS, overs_to_balls, parse_season, classify_stage
from phase4_features import compute_consec_dots_prior, compute_balls_since_boundary_prior, compute_prior_venue_stats, compute_prior_player_form
from phase5_pressure_index import WEIGHT_SCHEMES, compute_pressure_components, label_pressure, score_pressure

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RAW_BBL = ROOT / "data" / "raw" / "bbl_json"
PEOPLE_CSV = ROOT / "data" / "raw" / "people.csv"
PLAYER_META_CSV = ROOT / "data" / "raw" / "player_meta.csv"
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")


# ---------------------------------------------------------------------------
# 8a. K-Means Clustering
# ---------------------------------------------------------------------------
def run_clustering() -> dict:
    bat = pd.read_csv(PROCESSED / "player_batter_pressure_stats.csv")
    bowl = pd.read_csv(PROCESSED / "player_bowler_pressure_stats.csv")

    bat_feats = ["low_sr", "high_sr", "sr_diff", "high_avg", "high_dot_pct", "high_boundary_pct", "stability_score"]
    X_bat = StandardScaler().fit_transform(bat[bat_feats].fillna(bat[bat_feats].median()))
    bat_sil = {}
    for k in (3, 4, 5):
        lbls = KMeans(n_clusters=k, n_init=25, random_state=42).fit_predict(X_bat)
        bat_sil[k] = round(float(silhouette_score(X_bat, lbls)), 4)

    km_bat = KMeans(n_clusters=4, n_init=25, random_state=42)
    bat["cluster_id"] = km_bat.fit_predict(X_bat)
    # Name batter clusters deterministically from centroids
    b_prof = bat.groupby("cluster_id")[bat_feats].mean()
    bat_names = {}
    used = set()
    # Highest high_sr & sr_diff -> Clutch Accelerators
    c1 = (b_prof["high_sr"].rank() + b_prof["sr_diff"].rank()).idxmax()
    bat_names[c1] = "Clutch Accelerators"
    used.add(c1)
    # Highest high_avg & stability among remaining -> Crisis Anchors
    rem = b_prof.drop(index=list(used))
    c2 = (rem["high_avg"].rank() + rem["stability_score"].rank()).idxmax()
    bat_names[c2] = "Crisis Anchors"
    used.add(c2)
    # Lowest sr_diff (drops under pressure) among remaining -> Front-Runners (Low-Pressure Dominant)
    rem = b_prof.drop(index=list(used))
    c3 = rem["sr_diff"].idxmin()
    bat_names[c3] = "Low-Pressure Front-Runners"
    used.add(c3)
    # Remaining -> Steady Consolidators
    for c in b_prof.index:
        if c not in used:
            bat_names[c] = "Steady Accumulators"

    bat["archetype"] = bat["cluster_id"].map(bat_names)
    pca_b = PCA(n_components=2, random_state=42).fit_transform(X_bat)
    bat["pca1"], bat["pca2"] = pca_b[:, 0], pca_b[:, 1]
    bat.to_csv(PROCESSED / "cluster_batters.csv", index=False)

    bowl_feats = ["low_econ", "high_econ", "econ_diff", "high_dot_pct", "high_wkt_rate", "stability_score"]
    X_bowl = StandardScaler().fit_transform(bowl[bowl_feats].fillna(bowl[bowl_feats].median()))
    bowl_sil = {}
    for k in (3, 4, 5):
        lbls = KMeans(n_clusters=k, n_init=25, random_state=42).fit_predict(X_bowl)
        bowl_sil[k] = round(float(silhouette_score(X_bowl, lbls)), 4)

    km_bowl = KMeans(n_clusters=4, n_init=25, random_state=42)
    bowl["cluster_id"] = km_bowl.fit_predict(X_bowl)
    w_prof = bowl.groupby("cluster_id")[bowl_feats].mean()
    bowl_names = {}
    used_w = set()
    # Highest high_wkt_rate -> Strike Wicket-Takers
    w1 = w_prof["high_wkt_rate"].idxmax()
    bowl_names[w1] = "Pressure Strike Bowlers"
    used_w.add(w1)
    # Lowest high_econ among remaining -> Defensive Containers
    rem_w = w_prof.drop(index=list(used_w))
    w2 = rem_w["high_econ"].idxmin()
    bowl_names[w2] = "Pressure Containers"
    used_w.add(w2)
    # Highest econ_diff (leaks more under pressure) among remaining -> Pressure-Exposed Bowlers
    rem_w = w_prof.drop(index=list(used_w))
    w3 = rem_w["econ_diff"].idxmax()
    bowl_names[w3] = "High-Variance / Exposed"
    used_w.add(w3)
    for c in w_prof.index:
        if c not in used_w:
            bowl_names[c] = "Clutch Improvers"

    bowl["archetype"] = bowl["cluster_id"].map(bowl_names)
    pca_w = PCA(n_components=2, random_state=42).fit_transform(X_bowl)
    bowl["pca1"], bowl["pca2"] = pca_w[:, 0], pca_w[:, 1]
    bowl.to_csv(PROCESSED / "cluster_bowlers.csv", index=False)

    # Export cluster profile tables
    b_summary = bat.groupby("archetype")[bat_feats + ["total_balls"]].mean().round(2).reset_index()
    b_summary["count"] = bat.groupby("archetype").size().values
    b_summary["role"] = "Batter"
    w_summary = bowl.groupby("archetype")[bowl_feats + ["total_balls"]].mean().round(2).reset_index()
    w_summary["count"] = bowl.groupby("archetype").size().values
    w_summary["role"] = "Bowler"
    b_summary.to_csv(PROCESSED / "cluster_batter_profiles.csv", index=False)
    w_summary.to_csv(PROCESSED / "cluster_bowler_profiles.csv", index=False)

    # Plot clusters
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.scatterplot(data=bat, x="low_sr", y="high_sr", hue="archetype", style="archetype", s=80, ax=axes[0], palette="Set1")
    lims = [min(bat["low_sr"].min(), bat["high_sr"].min()) - 5, max(bat["low_sr"].max(), bat["high_sr"].max()) + 5]
    axes[0].plot(lims, lims, "k--", alpha=0.5, label="Equal SR (Low = High)")
    axes[0].set_title(f"Batter Pressure Archetypes (k=4, Sil={bat_sil[4]:.3f})")
    axes[0].set_xlabel("Low/Med Pressure SR")
    axes[0].set_ylabel("High/Extreme Pressure SR")

    sns.scatterplot(data=bowl, x="low_econ", y="high_econ", hue="archetype", style="archetype", s=80, ax=axes[1], palette="Dark2")
    elims = [min(bowl["low_econ"].min(), bowl["high_econ"].min()) - 0.5, max(bowl["low_econ"].max(), bowl["high_econ"].max()) + 0.5]
    axes[1].plot(elims, elims, "k--", alpha=0.5, label="Equal Econ (Low = High)")
    axes[1].set_title(f"Bowler Pressure Archetypes (k=4, Sil={bowl_sil[4]:.3f})")
    axes[1].set_xlabel("Low/Med Pressure Economy")
    axes[1].set_ylabel("High/Extreme Pressure Economy")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "adv_player_clusters.png", dpi=160)
    plt.close(fig)

    return {
        "batter_silhouette": bat_sil,
        "bowler_silhouette": bowl_sil,
        "batter_profiles": b_summary.to_dict(orient="records"),
        "bowler_profiles": w_summary.to_dict(orient="records"),
    }


# ---------------------------------------------------------------------------
# 8b. Matchups: Batters vs Pace & Spin Under Pressure
# ---------------------------------------------------------------------------
def classify_bowling_style(style_str: str) -> str:
    s = str(style_str or "").lower()
    if not s or s == "nan":
        return "Unknown"
    spin_terms = ("spin", "break", "orthodox", "googly", "chinaman", "wrist", "slow")
    if any(t in s for t in spin_terms):
        return "Spin"
    if any(t in s for t in ("fast", "medium", "seam", "pace")):
        return "Pace"
    return "Unknown"


def run_matchups(df: pd.DataFrame) -> dict:
    meta = pd.read_csv(PLAYER_META_CSV, dtype=str).fillna("")
    style_map = dict(zip(meta["cricsheet_id"], meta["bowling_style"]))
    df["bowling_style_raw"] = df["bowler_id"].map(style_map).fillna("")
    df["bowling_category"] = df["bowling_style_raw"].apply(classify_bowling_style)

    known = df[df["bowling_category"].isin(["Pace", "Spin"])].copy()
    known["regime"] = np.where(known["pressure_index"] >= 50.0, "High/Extreme", "Low/Medium")
    known["is_batter_dismissed"] = (known["player_out_id"] == known["batter_id"]).astype(int)

    coverage_pct = round(100.0 * known["is_legal_ball"].sum() / df["is_legal_ball"].sum(), 2)

    league_sum = (
        known.groupby(["bowling_category", "regime"])
        .agg(
            balls=("is_batter_ball", "sum"),
            runs=("runs_batter", "sum"),
            outs=("is_batter_dismissed", "sum"),
            dots=("is_batter_dot", "sum"),
            boundaries=("is_boundary", "sum"),
        )
        .reset_index()
    )
    league_sum["strike_rate"] = 100.0 * league_sum["runs"] / league_sum["balls"]
    league_sum["batting_avg"] = league_sum["runs"] / league_sum["outs"].clip(lower=1)
    league_sum["dot_pct"] = 100.0 * league_sum["dots"] / league_sum["balls"]
    league_sum["boundary_pct"] = 100.0 * league_sum["boundaries"] / league_sum["balls"]
    league_sum.to_csv(PROCESSED / "matchup_league_summary.csv", index=False)

    # Batter-level Pace vs Spin under High Pressure (min 75 balls vs Pace AND 75 balls vs Spin under High Pressure)
    hp = known[known["regime"] == "High/Extreme"]
    bat_ps = (
        hp.groupby(["batter_id", "batter", "bowling_category"])
        .agg(
            balls=("is_batter_ball", "sum"),
            runs=("runs_batter", "sum"),
            outs=("is_batter_dismissed", "sum"),
            boundaries=("is_boundary", "sum"),
        )
        .reset_index()
    )
    bat_ps["sr"] = 100.0 * bat_ps["runs"] / bat_ps["balls"].clip(lower=1)
    piv = bat_ps.pivot(index=["batter_id", "batter"], columns="bowling_category", values=["balls", "runs", "outs", "sr"]).fillna(0)
    piv.columns = [f"{cat.lower()}_{m}" for m, cat in piv.columns]
    piv = piv.reset_index()
    elig = piv[(piv["pace_balls"] >= 75) & (piv["spin_balls"] >= 75)].copy()
    elig["pace_minus_spin_sr"] = (elig["pace_sr"] - elig["spin_sr"]).round(2)
    elig.sort_values("pace_sr", ascending=False).to_csv(PROCESSED / "matchup_batter_pace_spin.csv", index=False)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=league_sum, x="bowling_category", y="strike_rate", hue="regime", ax=axes[0], palette="Set2")
    axes[0].set_title("IPL Scoring Rate: Pace vs Spin Across Pressure Regimes")
    axes[0].set_ylabel("Batter Strike Rate")
    axes[0].set_xlabel("Bowling Style")

    top_spin = elig.sort_values("spin_sr", ascending=False).head(8)
    top_pace = elig.sort_values("pace_sr", ascending=False).head(8)
    axes[1].scatter(elig["pace_sr"], elig["spin_sr"], alpha=0.65, color="#4a5568", s=55)
    for _, r in pd.concat([top_spin.head(4), top_pace.head(4)]).drop_duplicates("batter").iterrows():
        axes[1].annotate(r["batter"], (r["pace_sr"], r["spin_sr"]), fontsize=8, xytext=(4, 3), textcoords="offset points")
    axes[1].plot([90, 210], [90, 210], "r--", alpha=0.6, label="Equal vs Pace & Spin")
    axes[1].set_title("High-Pressure Batter SR: vs Pace vs Spin (min 75b each)")
    axes[1].set_xlabel("High-Pressure SR vs Pace")
    axes[1].set_ylabel("High-Pressure SR vs Spin")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "adv_pace_spin_matchups.png", dpi=160)
    plt.close(fig)

    return {
        "source": "mavaali/cricket-mcp player_meta.csv (compiled from ESPNCricinfo via cricketdata, matched by cricsheet_id)",
        "legal_ball_coverage_pct": coverage_pct,
        "league_summary": league_sum.round(2).to_dict(orient="records"),
        "top_hp_vs_pace": elig.sort_values("pace_sr", ascending=False).head(5)[["batter", "pace_balls", "pace_sr", "spin_balls", "spin_sr"]].round(2).to_dict(orient="records"),
        "top_hp_vs_spin": elig.sort_values("spin_sr", ascending=False).head(5)[["batter", "spin_balls", "spin_sr", "pace_balls", "pace_sr"]].round(2).to_dict(orient="records"),
    }


# ---------------------------------------------------------------------------
# 8c. Momentum: Consecutive Dot Balls -> Next-Ball Wicket Risk
# ---------------------------------------------------------------------------
def run_momentum(df: pd.DataFrame) -> dict:
    # Restrict to legal deliveries for clean per-ball wicket hazard
    leg = df[df["is_legal_ball"] == 1].copy()
    leg["dot_streak_bin"] = np.where(leg["consec_dot_balls"] >= 4, "4+", leg["consec_dot_balls"].astype(str))
    order = ["0", "1", "2", "3", "4+"]

    raw = (
        leg.groupby("dot_streak_bin")
        .agg(balls=("is_wicket", "size"), wickets=("is_wicket", "sum"), next_dot_pct=("is_dot_ball", lambda s: 100.0 * s.mean()))
        .reindex(order)
        .reset_index()
    )
    raw["raw_wicket_pct"] = 100.0 * raw["wickets"] / raw["balls"]

    # Stratified matched comparison controlling for (innings, phase, wickets_left_grp, pressure_label)
    leg["wkt_grp"] = pd.cut(leg["wickets_left"], bins=[-1, 3, 6, 10], labels=["Low (0-3)", "Mid (4-6)", "High (7-10)"])
    strata_cols = ["innings", "phase", "wkt_grp", "pressure_label"]
    strata_weights = leg.groupby(strata_cols, observed=True).size().rename("strata_n").reset_index()

    cell = (
        leg.groupby(strata_cols + ["dot_streak_bin"], observed=True)
        .agg(cell_n=("is_wicket", "size"), cell_wkts=("is_wicket", "sum"))
        .reset_index()
    )
    cell["cell_rate"] = cell["cell_wkts"] / cell["cell_n"]
    cell = cell.merge(strata_weights, on=strata_cols, how="left")

    # Direct standardization across common strata weights (only strata where cell_n >= 5)
    matched_rows = []
    for b in order:
        sub = cell[(cell["dot_streak_bin"] == b) & (cell["cell_n"] >= 5)]
        w_rate = 100.0 * np.average(sub["cell_rate"], weights=sub["strata_n"])
        matched_rows.append({"dot_streak_bin": b, "matched_wicket_pct": round(float(w_rate), 3)})
    mom_df = raw.merge(pd.DataFrame(matched_rows), on="dot_streak_bin")
    mom_df.to_csv(PROCESSED / "momentum_dot_ball_wicket.csv", index=False)

    # Logistic Regression controlling for match state to estimate adjusted Odds Ratio per consecutive dot
    lr_cols = ["consec_dot_balls", "innings", "phase_code", "balls_left", "wickets_left", "pressure_index", "batter_form_sr", "bowler_form_econ"]
    lr_sub = leg[lr_cols + ["is_wicket"]].dropna()
    X_lr = lr_sub[lr_cols].to_numpy(dtype=float)
    y_lr = lr_sub["is_wicket"].to_numpy(dtype=int)
    clf = LogisticRegression(max_iter=500, C=10.0)
    clf.fit(X_lr, y_lr)
    coef_dot = float(clf.coef_[0][0])
    or_dot = float(np.exp(coef_dot))

    # Plot
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(order))
    ax.bar(x - 0.18, mom_df["raw_wicket_pct"], width=0.36, label="Raw Next-Ball Wicket %", color="#cbd5e0", edgecolor="#4a5568")
    ax.bar(x + 0.18, mom_df["matched_wicket_pct"], width=0.36, label="Matched-Situation Wicket %", color="#e53e3e")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{o} prev dots" for o in order])
    ax.set_ylabel("Next-Ball Wicket Probability (%)")
    ax.set_title(f"Dot-Ball Momentum: Wicket Risk After Consecutive Dots (Adj. OR/dot = {or_dot:.3f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "adv_dot_ball_momentum.png", dpi=160)
    plt.close(fig)

    return {
        "table": mom_df.round(3).to_dict(orient="records"),
        "adjusted_log_odds_per_dot": round(coef_dot, 4),
        "adjusted_odds_ratio_per_dot": round(or_dot, 4),
    }


# ---------------------------------------------------------------------------
# 8d. Turning Points: Ball-by-Ball Win Probability & Pressure Charts
# ---------------------------------------------------------------------------
def run_turning_points(df: pd.DataFrame) -> dict:
    valid = df[df["team2_win_prob"].notna()].copy()
    valid = valid.sort_values(["match_id", "innings", "over", "ball_seq_in_over"]).reset_index(drop=True)
    valid["inn_ball_idx"] = valid.groupby(["match_id", "innings"]).cumcount() + 1
    valid["match_ball_idx"] = valid.groupby("match_id").cumcount() + 1

    # Compute ball-to-ball Team2 win probability swing
    valid["prev_t2_wp"] = valid.groupby("match_id")["team2_win_prob"].shift(1)
    valid["wp_swing"] = (valid["team2_win_prob"] - valid["prev_t2_wp"]).fillna(0.0)
    valid["abs_wp_swing"] = valid["wp_swing"].abs()

    # Export top 200 single-ball turning points across IPL history
    top_balls = (
        valid.sort_values("abs_wp_swing", ascending=False)
        .head(200)[
            [
                "match_id", "date", "season", "venue", "innings", "over_display",
                "legal_ball_in_over", "batting_team", "bowling_team", "batter", "bowler",
                "runs_total", "is_wicket", "wicket_kind", "pressure_index",
                "team2_win_prob", "wp_swing", "abs_wp_swing",
            ]
        ]
    )
    top_balls.to_csv(PROCESSED / "turning_points_top_balls.csv", index=False)

    # Pick 2 showcase thrillers (1 recent 2024-2026 match + 1 classic/final) with highest swing volatility
    match_drama = (
        valid[valid["innings"] == 2]
        .groupby(["match_id", "date", "season", "batting_team", "bowling_team", "match_stage"])
        .agg(
            max_swing=("abs_wp_swing", "max"),
            total_swing=("abs_wp_swing", "sum"),
            mean_pi=("pressure_index", "mean"),
        )
        .reset_index()
    )
    modern_thriller = match_drama[match_drama["season"] >= 2024].sort_values("total_swing", ascending=False).iloc[0]
    playoff_thriller = match_drama[match_drama["match_stage"] != "League"].sort_values("total_swing", ascending=False).iloc[0]
    showcase_ids = [int(modern_thriller["match_id"]), int(playoff_thriller["match_id"])]

    showcase_df = valid[valid["match_id"].isin(showcase_ids)].copy()
    showcase_df.to_csv(PROCESSED / "turning_points_showcase_matches.csv", index=False)

    # Plot ball-by-ball win prob & pressure for the 2 showcase matches
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5))
    for ax, mid, row_info in zip(axes, showcase_ids, [modern_thriller, playoff_thriller]):
        sub = valid[valid["match_id"] == mid].reset_index(drop=True)
        ax.plot(sub["match_ball_idx"], 100.0 * sub["team2_win_prob"], color="#1f77b4", linewidth=2.0, label=f"{row_info['batting_team']} (Chasing) Win Prob %")
        ax2 = ax.twinx()
        ax2.plot(sub["match_ball_idx"], sub["pressure_index"], color="#e53e3e", alpha=0.65, linewidth=1.4, label="Batting Pressure Index (0-100)")
        wkts = sub[sub["is_wicket"] == 1]
        ax.scatter(wkts["match_ball_idx"], 100.0 * wkts["team2_win_prob"], color="black", s=28, zorder=5, label="Wicket")
        # Innings break line
        inn1_end = sub.loc[sub["innings"] == 1, "match_ball_idx"].max()
        ax.axvline(inn1_end, color="gray", linestyle="--", linewidth=1)
        ax.set_title(
            f"Turning Points: {row_info['bowling_team']} vs {row_info['batting_team']} ({row_info['date']}, {row_info['match_stage']})"
        )
        ax.set_ylabel("Chasing Win Prob (%)")
        ax2.set_ylabel("Pressure Index (0-100)")
        ax.set_ylim(0, 100)
        ax2.set_ylim(0, 100)
        ax.legend(loc="upper left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Delivery Number in Match")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "adv_turning_points.png", dpi=160)
    plt.close(fig)

    return {
        "showcase_matches": [
            {
                "match_id": int(modern_thriller["match_id"]),
                "date": str(modern_thriller["date"]),
                "teams": f"{modern_thriller['bowling_team']} vs {modern_thriller['batting_team']}",
                "total_wp_swing": round(float(modern_thriller["total_swing"]), 2),
                "max_single_ball_swing": round(float(modern_thriller["max_swing"]), 3),
            },
            {
                "match_id": int(playoff_thriller["match_id"]),
                "date": str(playoff_thriller["date"]),
                "stage": str(playoff_thriller["match_stage"]),
                "teams": f"{playoff_thriller['bowling_team']} vs {playoff_thriller['batting_team']}",
                "total_wp_swing": round(float(playoff_thriller["total_swing"]), 2),
                "max_single_ball_swing": round(float(playoff_thriller["max_swing"]), 3),
            },
        ],
    }


# ---------------------------------------------------------------------------
# 8e. Cross-League Generalization: Big Bash League (BBL)
# ---------------------------------------------------------------------------
def parse_bbl_to_clean() -> tuple[pd.DataFrame, pd.DataFrame]:
    people_df = pd.read_csv(PEOPLE_CSV, dtype=str).fillna("")
    people = {
        r.identifier: {"unique_name": r.unique_name or r.name}
        for r in people_df.itertuples(index=False)
    }

    match_rows, deliv_rows = [], []
    json_files = sorted(glob.glob(str(RAW_BBL / "*.json")))
    for fp in json_files:
        mid = Path(fp).stem
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        info = data.get("info", {})
        if info.get("balls_per_over", 6) != 6:
            continue
        # Use men's BBL or keep gender column; Cricsheet bbl_json is Men's BBL!
        dates = info.get("dates", [])
        mdate = dates[0] if dates else None
        season = parse_season(str(info.get("season", mdate[:4] if mdate else 2015)).split("/")[0])
        venue = info.get("venue", "")
        city = info.get("city", "")
        teams = info.get("teams", [])
        if len(teams) < 2:
            continue
        t1, t2 = teams[0], teams[1]
        outcome = info.get("outcome", {})
        winner = outcome.get("winner")
        res = outcome.get("result", "win" if winner else "unknown")
        is_dls = int(outcome.get("method") == "D/L")
        stage = classify_stage(info.get("event", {}))
        reg = info.get("registry", {}).get("people", {})

        inn_list = data.get("innings", [])
        reg_inn = 0
        inn1_runs = None
        for inn in inn_list:
            if inn.get("super_over", False):
                continue
            reg_inn += 1
            if reg_inn > 2:
                continue
            bat_t = inn.get("team")
            bowl_t = t2 if bat_t == t1 else t1
            targ = inn.get("target", {})
            t_runs = targ.get("runs")
            t_overs = targ.get("overs")
            max_b = overs_to_balls(t_overs) if t_overs is not None else 120
            bat_won = float(bat_t == winner) if winner is not None else float("nan")
            tot_r = 0
            for ov in inn.get("overs", []):
                ov_num = int(ov["over"])
                leg_cnt = 0
                for seq, d in enumerate(ov.get("deliveries", []), start=1):
                    b_name = d.get("batter")
                    b_id = reg.get(b_name, b_name)
                    b_canon = people[b_id]["unique_name"] if b_id in people else b_name
                    w_name = d.get("bowler")
                    w_id = reg.get(w_name, w_name)
                    w_canon = people[w_id]["unique_name"] if w_id in people else w_name
                    runs = d.get("runs", {})
                    rb = int(runs.get("batter", 0))
                    rt = int(runs.get("total", 0))
                    ex = d.get("extras", {})
                    wides = int(ex.get("wides", 0))
                    nbs = int(ex.get("noballs", 0))
                    is_w = int(wides > 0)
                    is_nb = int(nbs > 0)
                    is_leg = int(is_w == 0 and is_nb == 0)
                    is_bat_b = int(is_w == 0)
                    if is_leg:
                        leg_cnt += 1
                    tot_r += rt
                    wkts = d.get("wickets", [])
                    is_wk = int(len(wkts) > 0)
                    p_out_id = None
                    is_bw = 0
                    if wkts:
                        po = wkts[0].get("player_out")
                        p_out_id = reg.get(po, po)
                        is_bw = int(wkts[0].get("kind") in BOWLER_WICKET_KINDS)
                    deliv_rows.append({
                        "match_id": mid,
                        "date": mdate,
                        "season": season,
                        "venue": venue,
                        "match_stage": stage,
                        "is_playoff": int(stage != "League"),
                        "is_dls": is_dls,
                        "innings": reg_inn,
                        "batting_team": bat_t,
                        "bowling_team": bowl_t,
                        "over": ov_num,
                        "over_display": ov_num + 1,
                        "ball_seq_in_over": seq,
                        "legal_ball_in_over": leg_cnt if is_leg else 0,
                        "batter": b_canon,
                        "batter_id": b_id,
                        "bowler": w_canon,
                        "bowler_id": w_id,
                        "runs_batter": rb,
                        "runs_total": rt,
                        "runs_bowler_conceded": rb + wides + nbs,
                        "is_wide": is_w,
                        "is_noball": is_nb,
                        "is_legal_ball": is_leg,
                        "is_batter_ball": is_bat_b,
                        "is_dot_ball": int(is_leg == 1 and rt == 0),
                        "is_batter_dot": int(is_bat_b == 1 and rb == 0),
                        "is_four": int(rb == 4),
                        "is_six": int(rb == 6),
                        "is_boundary": int(rb in (4, 6)),
                        "is_wicket": is_wk,
                        "player_out_id": p_out_id,
                        "is_bowler_wicket": is_bw,
                        "target_runs": t_runs,
                        "target_overs": t_overs,
                        "max_balls": max_b,
                        "batting_team_won": bat_won,
                    })
            if reg_inn == 1:
                inn1_runs = tot_r
        match_rows.append({
            "match_id": mid,
            "date": mdate,
            "season": season,
            "venue": venue,
            "outcome_result": res,
            "is_dls": is_dls,
            "innings1_runs": inn1_runs,
        })
    return pd.DataFrame(match_rows), pd.DataFrame(deliv_rows)


def run_bbl_cross_league(ipl_df: pd.DataFrame) -> dict:
    bbl_m, bbl_d = parse_bbl_to_clean()
    bbl_d = bbl_d.sort_values(["date", "match_id", "innings", "over", "ball_seq_in_over"]).reset_index(drop=True)

    # Apply same Phase 4 feature logic cleanly
    bbl_d["phase"] = np.where(bbl_d["over_display"] <= 6, "Powerplay", np.where(bbl_d["over_display"] <= 15, "Middle", "Death"))
    bbl_d["phase_code"] = np.where(bbl_d["phase"] == "Powerplay", 0, np.where(bbl_d["phase"] == "Middle", 1, 2))
    bbl_d["match_importance"] = np.where(bbl_d["match_stage"] == "Final", 1.50, np.where(bbl_d["is_playoff"] == 1, 1.25, 1.00))

    g_inn = bbl_d.groupby(["match_id", "innings"], sort=False)
    bbl_d["runs_so_far"] = g_inn["runs_total"].cumsum() - bbl_d["runs_total"]
    bbl_d["wickets_lost_so_far"] = g_inn["is_wicket"].cumsum() - bbl_d["is_wicket"]
    bbl_d["wickets_left"] = (10 - bbl_d["wickets_lost_so_far"]).clip(0, 10)
    bbl_d["balls_bowled"] = g_inn["is_legal_ball"].cumsum() - bbl_d["is_legal_ball"]
    bbl_d["balls_left"] = (bbl_d["max_balls"] - bbl_d["balls_bowled"]).clip(lower=0)
    bbl_d["crr"] = np.where(bbl_d["balls_bowled"] > 0, bbl_d["runs_so_far"] * 6.0 / bbl_d["balls_bowled"], 0.0)
    bbl_d["runs_left"] = np.where(bbl_d["innings"] == 2, np.maximum(0.0, bbl_d["target_runs"] - bbl_d["runs_so_far"]), np.nan)
    bbl_d["rrr"] = np.where(
        bbl_d["innings"] == 2,
        np.where(bbl_d["balls_left"] > 0, bbl_d["runs_left"] * 6.0 / bbl_d["balls_left"], np.where(bbl_d["runs_left"] > 0, 36.0, 0.0)),
        np.nan,
    )
    bbl_d["initial_rrr"] = np.where(bbl_d["innings"] == 2, bbl_d["target_runs"] * 6.0 / bbl_d["max_balls"], np.nan)
    bbl_d["rrr_minus_crr"] = np.where(bbl_d["innings"] == 2, bbl_d["rrr"] - bbl_d["crr"], np.nan)

    for w in (6, 12):
        bbl_d[f"runs_last_{w}"] = g_inn["runs_total"].transform(lambda s, win=w: s.shift(1).rolling(win, min_periods=1).sum()).fillna(0.0)
        bbl_d[f"dots_last_{w}"] = g_inn["is_dot_ball"].transform(lambda s, win=w: s.shift(1).rolling(win, min_periods=1).sum()).fillna(0.0)
        bbl_d[f"wkts_last_{w}"] = g_inn["is_wicket"].transform(lambda s, win=w: s.shift(1).rolling(win, min_periods=1).sum()).fillna(0.0)

    inn_keys = (bbl_d["match_id"].astype(str) + "_" + bbl_d["innings"].astype(str)).to_numpy()
    bbl_d["consec_dot_balls"] = compute_consec_dots_prior(bbl_d["is_dot_ball"].to_numpy(), inn_keys)
    bbl_d["balls_since_boundary"] = compute_balls_since_boundary_prior(bbl_d["is_boundary"].to_numpy(), bbl_d["is_legal_ball"].to_numpy(), inn_keys)

    bbl_d["partnership_id"] = bbl_d["wickets_lost_so_far"]
    g_part = bbl_d.groupby(["match_id", "innings", "partnership_id"], sort=False)
    bbl_d["partnership_runs"] = g_part["runs_total"].cumsum() - bbl_d["runs_total"]
    bbl_d["partnership_balls"] = g_part["is_legal_ball"].cumsum() - bbl_d["is_legal_ball"]

    mv, vp = compute_prior_venue_stats(bbl_m, bbl_d)
    bbl_d = bbl_d.merge(mv, on="match_id", how="left").merge(vp, on=["match_id", "innings", "phase"], how="left")
    bbl_d["inn1_par_gap_rr"] = np.where(bbl_d["innings"] == 1, bbl_d["venue_phase_par_rr"] - bbl_d["crr"], np.nan)
    bf, wf = compute_prior_player_form(bbl_d)
    bbl_d = bbl_d.merge(bf, on=["match_id", "batter_id"], how="left").merge(wf, on=["match_id", "bowler_id"], how="left")

    comps = compute_pressure_components(bbl_d)
    bbl_d["pressure_index"] = score_pressure(bbl_d, comps, WEIGHT_SCHEMES["Baseline"]).round(2)
    bbl_d["pressure_label"] = label_pressure(bbl_d["pressure_index"])

    # Zero-shot IPL Win-Probability evaluation on BBL
    art1 = joblib.load(MODELS_DIR / "win_prob_inn1.joblib")
    art2 = joblib.load(MODELS_DIR / "win_prob_inn2.joblib")
    valid_bbl = bbl_d[bbl_d["batting_team_won"].notna()].copy()
    valid_bbl["batting_team_won"] = valid_bbl["batting_team_won"].astype(int)

    b1 = valid_bbl[valid_bbl["innings"] == 1]
    b2 = valid_bbl[valid_bbl["innings"] == 2]
    p1 = np.clip(art1["model"].predict_proba(b1[art1["features"]].to_numpy(dtype=float))[:, 1], 1e-6, 1 - 1e-6)
    p2 = np.clip(art2["model"].predict_proba(b2[art2["features"]].to_numpy(dtype=float))[:, 1], 1e-6, 1 - 1e-6)
    y_all = np.concatenate([b1["batting_team_won"].to_numpy(), b2["batting_team_won"].to_numpy()])
    p_all = np.concatenate([p1, p2])

    bbl_eval = {
        "bbl_matches": int(len(bbl_m)),
        "bbl_deliveries": int(len(bbl_d)),
        "bbl_inn1_model_used": art1["model_name"],
        "bbl_inn2_model_used": art2["model_name"],
        "bbl_inn1_logloss": round(float(log_loss(b1["batting_team_won"], p1)), 4),
        "bbl_inn1_auc": round(float(roc_auc_score(b1["batting_team_won"], p1)), 4),
        "bbl_inn2_logloss": round(float(log_loss(b2["batting_team_won"], p2)), 4),
        "bbl_inn2_auc": round(float(roc_auc_score(b2["batting_team_won"], p2)), 4),
        "bbl_pooled_logloss": round(float(log_loss(y_all, p_all)), 4),
        "bbl_pooled_brier": round(float(brier_score_loss(y_all, p_all)), 4),
        "bbl_pooled_auc": round(float(roc_auc_score(y_all, p_all)), 4),
    }

    # Compare IPL vs BBL structural metrics
    def league_stats(d: pd.DataFrame, league_name: str) -> pd.DataFrame:
        g = (
            d.groupby("pressure_label", observed=False)
            .agg(
                deliveries=("runs_total", "size"),
                legal_balls=("is_legal_ball", "sum"),
                runs=("runs_total", "sum"),
                wkts=("is_wicket", "sum"),
                dots=("is_dot_ball", "sum"),
            )
            .reset_index()
        )
        g["league"] = league_name
        g["run_rate"] = 6.0 * g["runs"] / g["legal_balls"]
        g["wicket_pct_per_ball"] = 100.0 * g["wkts"] / g["legal_balls"]
        g["dot_pct"] = 100.0 * g["dots"] / g["legal_balls"]
        g["share_pct"] = 100.0 * g["deliveries"] / len(d)
        return g

    cmp_df = pd.concat([league_stats(ipl_df, "IPL"), league_stats(bbl_d, "BBL")], ignore_index=True)
    cmp_df.to_csv(PROCESSED / "cross_league_ipl_vs_bbl.csv", index=False)

    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.barplot(data=cmp_df, x="pressure_label", y="wicket_pct_per_ball", hue="league", ax=axes[0], palette="Set1")
    axes[0].set_title("Wicket Rate Across Pressure Zones: IPL vs BBL")
    axes[0].set_ylabel("Wickets per 100 Balls")
    axes[0].set_xlabel("Pressure Zone")

    sns.barplot(data=cmp_df, x="pressure_label", y="run_rate", hue="league", ax=axes[1], palette="Set1")
    axes[1].set_title("Run Rate Across Pressure Zones: IPL vs BBL")
    axes[1].set_ylabel("Runs per Over")
    axes[1].set_xlabel("Pressure Zone")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "adv_cross_league_ipl_bbl.png", dpi=160)
    plt.close(fig)

    ipl_rr = round(float(6.0 * ipl_df["runs_total"].sum() / ipl_df["is_legal_ball"].sum()), 2)
    bbl_rr = round(float(6.0 * bbl_d["runs_total"].sum() / bbl_d["is_legal_ball"].sum()), 2)
    bbl_eval["ipl_overall_rr"] = ipl_rr
    bbl_eval["bbl_overall_rr"] = bbl_rr
    bbl_eval["ipl_mean_pi"] = round(float(ipl_df["pressure_index"].mean()), 2)
    bbl_eval["bbl_mean_pi"] = round(float(bbl_d["pressure_index"].mean()), 2)
    return bbl_eval


def main() -> None:
    ipl_df = pd.read_csv(PROCESSED / "ipl_with_win_prob.csv")

    res_8a = run_clustering()
    res_8b = run_matchups(ipl_df)
    res_8c = run_momentum(ipl_df)
    res_8d = run_turning_points(ipl_df)
    res_8e = run_bbl_cross_league(ipl_df)

    full = {
        "8a_clustering": res_8a,
        "8b_matchups": res_8b,
        "8c_momentum": res_8c,
        "8d_turning_points": res_8d,
        "8e_bbl_cross_league": res_8e,
    }
    with open(PROCESSED / "phase8_advanced_summary.json", "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2)

    md = [
        "# Phase 8: Advanced Analytics Summary",
        "",
        "## 8a. K-Means Player Archetypes (k=4)",
        f"- **Batter Silhouette Scores (k=3,4,5):** {res_8a['batter_silhouette']}",
        f"- **Bowler Silhouette Scores (k=3,4,5):** {res_8a['bowler_silhouette']}",
        "- Archetypes exported to `data/processed/cluster_batters.csv` and `cluster_bowlers.csv`.",
        "",
        "## 8b. Pace vs Spin Matchups Under Pressure",
        f"- **Source:** {res_8b['source']}",
        f"- **Legal Ball Coverage:** {res_8b['legal_ball_coverage_pct']}%",
        "",
        "## 8c. Dot-Ball Momentum Effect",
        f"- **Adjusted Odds Ratio per consecutive dot ball (controlling for innings, phase, balls/wickets left, Pressure Index, batter/bowler form):** {res_8c['adjusted_odds_ratio_per_dot']}",
        "",
        "## 8d. Match Turning Points",
        f"- Showcase matches plotted in `reports/figures/adv_turning_points.png` and top 200 turning-point balls exported.",
        "",
        "## 8e. Cross-League Generalization (Big Bash League, BBL)",
        f"- **BBL Dataset:** {res_8e['bbl_matches']} matches, {res_8e['bbl_deliveries']:,} deliveries",
        f"- **Overall Run Rate:** IPL {res_8e['ipl_overall_rr']} vs BBL {res_8e['bbl_overall_rr']}",
        f"- **Zero-Shot IPL Model Performance on BBL:** Pooled LogLoss = {res_8e['bbl_pooled_logloss']}, Brier = {res_8e['bbl_pooled_brier']}, ROC-AUC = {res_8e['bbl_pooled_auc']} (Inn1 AUC = {res_8e['bbl_inn1_auc']}, Inn2 AUC = {res_8e['bbl_inn2_auc']})",
    ]
    (ROOT / "reports" / "phase8_advanced.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(full, indent=2))


if __name__ == "__main__":
    main()
