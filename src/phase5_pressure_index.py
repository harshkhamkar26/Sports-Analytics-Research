"""
Phase 5: Pressure Index (0-100) + Weight Sensitivity Analysis
Computes transparent, strictly pre-ball 0-100 Pressure Index separately for:
  - 1st Innings (par-anchored: pace gap vs prior venue/phase par, wicket depletion, dot-ball squeeze, stage/importance)
  - 2nd Innings (target-anchored: RRR & RRR-CRR gap, wicket depletion, dot-ball squeeze, crunch/importance)
Assigns labels: Low [0,25), Medium [25,50), High [50,75), Extreme [75,100].
Tests sensitivity of batter and bowler high-pressure rankings across 5 weight schemes.
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr, kendalltau

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")

WEIGHT_SCHEMES = {
    "Baseline": {
        "inn1": (0.35, 0.30, 0.20, 0.15),
        "inn2": (0.40, 0.30, 0.15, 0.15),
    },
    "Pace_RRR_Heavy": {
        "inn1": (0.50, 0.25, 0.15, 0.10),
        "inn2": (0.55, 0.20, 0.15, 0.10),
    },
    "Wicket_Heavy": {
        "inn1": (0.25, 0.45, 0.15, 0.15),
        "inn2": (0.30, 0.45, 0.10, 0.15),
    },
    "Momentum_Heavy": {
        "inn1": (0.30, 0.25, 0.35, 0.10),
        "inn2": (0.30, 0.25, 0.30, 0.15),
    },
    "Crunch_Stage_Heavy": {
        "inn1": (0.30, 0.25, 0.15, 0.30),
        "inn2": (0.30, 0.25, 0.15, 0.30),
    },
}


def compute_pressure_components(df: pd.DataFrame) -> pd.DataFrame:
    """Compute normalized [0, 1] pre-ball pressure components for both innings."""
    max_b = df["max_balls"].clip(lower=6).to_numpy(dtype=float)
    balls_b = df["balls_bowled"].to_numpy(dtype=float)
    balls_l = df["balls_left"].to_numpy(dtype=float)
    wkts = df["wickets_lost_so_far"].to_numpy(dtype=float)
    crr = df["crr"].to_numpy(dtype=float)
    par_rr = df["venue_phase_par_rr"].to_numpy(dtype=float)
    dots12 = df["dots_last_12"].to_numpy(dtype=float)
    consec_dots = df["consec_dot_balls"].to_numpy(dtype=float)
    imp = df["match_importance"].to_numpy(dtype=float)

    # 1. Pace / RRR component
    pace_gap_1 = np.where(balls_b >= 6, par_rr - crr, 0.0)
    c_pace_1 = np.clip((pace_gap_1 + 1.5) / 5.5, 0.0, 1.0)

    rrr = df["rrr"].fillna(0.0).to_numpy(dtype=float)
    rrr_gap = df["rrr_minus_crr"].fillna(0.0).to_numpy(dtype=float)
    runs_left = df["runs_left"].fillna(0.0).to_numpy(dtype=float)
    c_abs_rrr = np.clip((rrr - 5.5) / 9.5, 0.0, 1.0)
    c_gap_rrr = np.clip((rrr_gap + 1.5) / 9.0, 0.0, 1.0)
    c_pace_2 = np.where(runs_left <= 0, 0.0, 0.55 * c_abs_rrr + 0.45 * c_gap_rrr)

    # 2. Wickets depletion + early-shock component
    frac_elapsed = np.clip(balls_b / max_b, 0.0, 1.0)
    expected_wkts_1 = 4.5 * frac_elapsed
    shock_1 = np.clip((wkts - expected_wkts_1) / 3.5, 0.0, 1.0)
    c_wkts_1 = np.clip(0.60 * (wkts / 8.0) + 0.40 * shock_1, 0.0, 1.0)

    expected_wkts_2 = 5.0 * frac_elapsed
    shock_2 = np.clip((wkts - expected_wkts_2) / 3.5, 0.0, 1.0)
    c_wkts_2 = np.clip(0.65 * (wkts / 8.0) + 0.35 * shock_2, 0.0, 1.0)

    # 3. Momentum dot-ball squeeze component
    c_mom = np.clip(0.50 * np.clip(dots12 / 8.0, 0.0, 1.0) + 0.50 * np.clip(consec_dots / 4.0, 0.0, 1.0), 0.0, 1.0)

    # 4. Stage / Crunch / Match Importance component
    imp_norm = np.clip((imp - 1.0) / 0.5, 0.0, 1.0)
    c_stage_1 = np.clip(0.70 * frac_elapsed + 0.30 * imp_norm, 0.0, 1.0)
    c_stage_2 = np.clip(0.70 * (1.0 - np.clip(balls_l / max_b, 0.0, 1.0)) + 0.30 * imp_norm, 0.0, 1.0)

    out = pd.DataFrame({
        "p_comp_pace": np.where(df["innings"] == 1, c_pace_1, c_pace_2),
        "p_comp_wickets": np.where(df["innings"] == 1, c_wkts_1, c_wkts_2),
        "p_comp_momentum": c_mom,
        "p_comp_stage": np.where(df["innings"] == 1, c_stage_1, c_stage_2),
    })
    return out


def score_pressure(df: pd.DataFrame, comps: pd.DataFrame, scheme: dict) -> np.ndarray:
    w1 = scheme["inn1"]
    w2 = scheme["inn2"]
    is_inn1 = (df["innings"] == 1).to_numpy()

    s1 = 100.0 * (
        w1[0] * comps["p_comp_pace"].to_numpy()
        + w1[1] * comps["p_comp_wickets"].to_numpy()
        + w1[2] * comps["p_comp_momentum"].to_numpy()
        + w1[3] * comps["p_comp_stage"].to_numpy()
    )
    s2 = 100.0 * (
        w2[0] * comps["p_comp_pace"].to_numpy()
        + w2[1] * comps["p_comp_wickets"].to_numpy()
        + w2[2] * comps["p_comp_momentum"].to_numpy()
        + w2[3] * comps["p_comp_stage"].to_numpy()
    )
    return np.clip(np.where(is_inn1, s1, s2), 0.0, 100.0)


def label_pressure(scores: np.ndarray | pd.Series) -> pd.Categorical:
    bins = [-0.01, 25.0, 50.0, 75.0, 100.01]
    labels = ["Low", "Medium", "High", "Extreme"]
    return pd.cut(scores, bins=bins, labels=labels, right=False)


def main() -> None:
    df = pd.read_csv(PROCESSED / "ipl_features.csv")
    comps = compute_pressure_components(df)
    for col in comps.columns:
        df[col] = comps[col].round(4)

    # Baseline Pressure Index
    df["pressure_index"] = score_pressure(df, comps, WEIGHT_SCHEMES["Baseline"]).round(2)
    df["pressure_label"] = label_pressure(df["pressure_index"])

    # Sanity check: 0-100 bounds
    assert (df["pressure_index"] >= 0).all() and (df["pressure_index"] <= 100).all()

    # Label distribution
    dist = (
        df.groupby(["innings", "pressure_label"], observed=False)
        .size()
        .reset_index(name="deliveries")
    )
    dist["pct"] = dist.groupby("innings")["deliveries"].transform(lambda s: 100.0 * s / s.sum())
    dist.to_csv(PROCESSED / "pressure_distribution.csv", index=False)

    # Weight Sensitivity Analysis (Batters: High/Extreme SR; Bowlers: High/Extreme Econ)
    batter_ranks = {}
    bowler_ranks = {}
    min_hp_balls_bat = 250
    min_hp_balls_bowl = 250

    # To compare on a consistent player pool, identify players with >= 250 HP balls in Baseline
    hp_base = df[df["pressure_index"] >= 50.0]
    eligible_batters = (
        hp_base.groupby("batter")["is_batter_ball"].sum().loc[lambda s: s >= min_hp_balls_bat].index.tolist()
    )
    eligible_bowlers = (
        hp_base.groupby("bowler")["is_legal_ball"].sum().loc[lambda s: s >= min_hp_balls_bowl].index.tolist()
    )

    for sname, scheme in WEIGHT_SCHEMES.items():
        pi_vals = score_pressure(df, comps, scheme)
        hp_mask = pi_vals >= 50.0

        bat_sub = df[hp_mask & df["batter"].isin(eligible_batters)]
        b_stat = (
            bat_sub.groupby("batter")
            .agg(runs=("runs_batter", "sum"), balls=("is_batter_ball", "sum"))
            .assign(sr=lambda x: 100.0 * x["runs"] / x["balls"].clip(lower=1))
        )
        batter_ranks[sname] = b_stat["sr"].reindex(eligible_batters).rank(ascending=False)

        bowl_sub = df[hp_mask & df["bowler"].isin(eligible_bowlers)]
        w_stat = (
            bowl_sub.groupby("bowler")
            .agg(runs=("runs_bowler_conceded", "sum"), balls=("is_legal_ball", "sum"))
            .assign(econ=lambda x: 6.0 * x["runs"] / x["balls"].clip(lower=1))
        )
        bowler_ranks[sname] = w_stat["econ"].reindex(eligible_bowlers).rank(ascending=True)

    bat_rank_df = pd.DataFrame(batter_ranks)
    bowl_rank_df = pd.DataFrame(bowler_ranks)

    sens_rows = []
    base_bat_top10 = set(bat_rank_df["Baseline"].nsmallest(10).index)
    base_bowl_top10 = set(bowl_rank_df["Baseline"].nsmallest(10).index)
    for sname in WEIGHT_SCHEMES:
        rho_bat, _ = spearmanr(bat_rank_df["Baseline"], bat_rank_df[sname])
        tau_bat, _ = kendalltau(bat_rank_df["Baseline"], bat_rank_df[sname])
        top10_bat_ov = len(base_bat_top10 & set(bat_rank_df[sname].nsmallest(10).index))

        rho_bowl, _ = spearmanr(bowl_rank_df["Baseline"], bowl_rank_df[sname])
        tau_bowl, _ = kendalltau(bowl_rank_df["Baseline"], bowl_rank_df[sname])
        top10_bowl_ov = len(base_bowl_top10 & set(bowl_rank_df[sname].nsmallest(10).index))

        sens_rows.append({
            "scheme": sname,
            "eligible_batters": len(eligible_batters),
            "batter_spearman_rho": round(float(rho_bat), 4),
            "batter_kendall_tau": round(float(tau_bat), 4),
            "batter_top10_overlap": int(top10_bat_ov),
            "eligible_bowlers": len(eligible_bowlers),
            "bowler_spearman_rho": round(float(rho_bowl), 4),
            "bowler_kendall_tau": round(float(tau_bowl), 4),
            "bowler_top10_overlap": int(top10_bowl_ov),
        })

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(PROCESSED / "pressure_weight_sensitivity.csv", index=False)

    # Save enriched dataset
    df.to_csv(PROCESSED / "ipl_features_pressure.csv", index=False)

    # Plot 1: Distribution of Pressure Index by Innings
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for inn_val, lbl, clr in [(1, "1st Innings", "#1f77b4"), (2, "2nd Innings", "#d62728")]:
        sns.kdeplot(df.loc[df["innings"] == inn_val, "pressure_index"], ax=axes[0], label=lbl, fill=True, alpha=0.25, color=clr)
    for cut in [25, 50, 75]:
        axes[0].axvline(cut, color="gray", linestyle="--", linewidth=0.9)
    axes[0].set_title("Pressure Index (0–100) Density by Innings")
    axes[0].set_xlabel("Pressure Index")
    axes[0].legend()

    sns.barplot(data=dist, x="pressure_label", y="pct", hue="innings", ax=axes[1], palette="Set2")
    axes[1].set_title("Share of Deliveries by Pressure Zone")
    axes[1].set_ylabel("% of Deliveries")
    axes[1].set_xlabel("Pressure Zone")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pressure_distribution.png", dpi=160)
    plt.close(fig)

    # Plot 2: Actual outcomes (run rate & wicket rate) across Pressure Zones (empirical validation!)
    emp = (
        df.groupby("pressure_label", observed=False)
        .agg(
            deliveries=("runs_total", "size"),
            legal_balls=("is_legal_ball", "sum"),
            runs=("runs_total", "sum"),
            wkts=("is_wicket", "sum"),
            dots=("is_dot_ball", "sum"),
        )
        .reset_index()
    )
    emp["run_rate"] = 6.0 * emp["runs"] / emp["legal_balls"]
    emp["wicket_pct_per_ball"] = 100.0 * emp["wkts"] / emp["legal_balls"]
    emp["dot_pct"] = 100.0 * emp["dots"] / emp["legal_balls"]
    emp.to_csv(PROCESSED / "pressure_empirical_check.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.barplot(data=emp, x="pressure_label", y="wicket_pct_per_ball", ax=axes[0], palette="Reds")
    axes[0].set_title("Wicket Rate per 100 Legal Balls by Pressure Zone")
    axes[0].set_ylabel("Wickets per 100 Balls")
    axes[0].set_xlabel("Pressure Zone")

    sns.barplot(data=emp, x="pressure_label", y="run_rate", ax=axes[1], palette="Blues")
    axes[1].set_title("Scoring Run Rate by Pressure Zone")
    axes[1].set_ylabel("Runs per Over")
    axes[1].set_xlabel("Pressure Zone")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pressure_empirical_outcomes.png", dpi=160)
    plt.close(fig)

    summary = {
        "mean_pi_inn1": round(float(df.loc[df["innings"] == 1, "pressure_index"].mean()), 2),
        "mean_pi_inn2": round(float(df.loc[df["innings"] == 2, "pressure_index"].mean()), 2),
        "distribution": dist.round(2).to_dict(orient="records"),
        "empirical_outcomes": emp[["pressure_label", "deliveries", "run_rate", "wicket_pct_per_ball", "dot_pct"]].round(3).to_dict(orient="records"),
        "sensitivity": sens_rows,
    }
    with open(PROCESSED / "phase5_pressure_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    md = [
        "# Phase 5: Pressure Index (0–100) & Sensitivity Analysis",
        "",
        "## 1. Transparent Formula Design",
        "- **1st Innings (Par-Anchored):** `PI = 100 * (0.35 * PaceDeficit + 0.30 * WicketDepletion + 0.20 * DotBallSqueeze + 0.15 * StageImportance)`",
        "- **2nd Innings (Target-Anchored):** `PI = 100 * (0.40 * RRR_Difficulty + 0.30 * WicketDepletion + 0.15 * DotBallSqueeze + 0.15 * CrunchImportance)`",
        "- **Labels:** `Low` [0, 25), `Medium` [25, 50), `High` [50, 75), `Extreme` [75, 100].",
        "",
        "## 2. Empirical Validation Across Pressure Zones",
        "",
        "| Zone | Deliveries | Run Rate | Wickets / 100 Balls | Dot % |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in summary["empirical_outcomes"]:
        md.append(f"| {r['pressure_label']} | {r['deliveries']:,} | {r['run_rate']:.2f} | {r['wicket_pct_per_ball']:.2f} | {r['dot_pct']:.1f}% |")
    md += [
        "",
        "## 3. Weight Sensitivity Analysis (vs. Baseline Rankings, min 250 HP balls)",
        "",
        "| Scheme | Batter Spearman ρ | Batter Top-10 Overlap | Bowler Spearman ρ | Bowler Top-10 Overlap |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in sens_rows:
        md.append(f"| {r['scheme']} | {r['batter_spearman_rho']:.4f} | {r['batter_top10_overlap']}/10 | {r['bowler_spearman_rho']:.4f} | {r['bowler_top10_overlap']}/10 |")
    (ROOT / "reports" / "phase5_pressure_index.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
