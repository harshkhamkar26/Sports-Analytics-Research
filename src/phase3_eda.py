"""
Phase 3: Exploratory Data Analysis (EDA)
Analyzes scoring, wickets, dot-ball rate, boundaries, and economy by:
  - Phase (Powerplay 1-6, Middle 7-15, Death 16-20)
  - Innings (1st vs 2nd)
  - Season (2008-2026)
  - Venue (all 36 standardized venues)
Generates summary CSVs in data/processed/eda_*.csv, charts in reports/figures/,
and reports/phase3_eda.md.
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")


def assign_phase(over_display: pd.Series) -> pd.Series:
    return np.where(
        over_display <= 6,
        "Powerplay (1-6)",
        np.where(over_display <= 15, "Middle (7-15)", "Death (16-20)"),
    )


def agg_metrics(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    g = (
        df.groupby(group_cols, observed=True)
        .agg(
            deliveries=("runs_total", "size"),
            legal_balls=("is_legal_ball", "sum"),
            total_runs=("runs_total", "sum"),
            bowler_runs=("runs_bowler_conceded", "sum"),
            wickets=("is_wicket", "sum"),
            dots=("is_dot_ball", "sum"),
            fours=("is_four", "sum"),
            sixes=("is_six", "sum"),
            boundaries=("is_boundary", "sum"),
        )
        .reset_index()
    )
    g["overs"] = g["legal_balls"] / 6.0
    g["run_rate"] = np.where(g["overs"] > 0, g["total_runs"] / g["overs"], np.nan)
    g["economy_rate"] = np.where(g["overs"] > 0, g["bowler_runs"] / g["overs"], np.nan)
    g["wickets_per_over"] = np.where(g["overs"] > 0, g["wickets"] / g["overs"], np.nan)
    g["dot_pct"] = np.where(g["legal_balls"] > 0, 100.0 * g["dots"] / g["legal_balls"], np.nan)
    g["boundary_pct"] = np.where(g["legal_balls"] > 0, 100.0 * g["boundaries"] / g["legal_balls"], np.nan)
    g["balls_per_wicket"] = np.where(g["wickets"] > 0, g["legal_balls"] / g["wickets"], np.nan)
    return g


def main() -> None:
    matches = pd.read_csv(PROCESSED / "ipl_matches_clean.csv")
    deliv = pd.read_csv(PROCESSED / "ipl_deliveries_clean.csv")

    deliv["phase"] = assign_phase(deliv["over_display"])
    phase_order = ["Powerplay (1-6)", "Middle (7-15)", "Death (16-20)"]
    deliv["phase"] = pd.Categorical(deliv["phase"], categories=phase_order, ordered=True)

    # 1. Phase x Innings
    phase_inn = agg_metrics(deliv, ["innings", "phase"])
    phase_inn.to_csv(PROCESSED / "eda_by_phase_innings.csv", index=False)

    # 2. Over-by-over x Innings
    over_inn = agg_metrics(deliv, ["innings", "over_display"])
    over_inn.to_csv(PROCESSED / "eda_over_by_over.csv", index=False)

    # 3. Season trends (exclude DLS/no-result for 1st-innings par avg, keep all for overall RR)
    season_deliv = agg_metrics(deliv, ["season"])
    valid_m = matches[(matches["is_dls"] == 0) & (matches["outcome_result"] == "win")].copy()
    valid_m["chase_won"] = (valid_m["winner"] == valid_m["innings2_team"]).astype(int)
    season_m = (
        valid_m.groupby("season")
        .agg(
            completed_non_dls_matches=("match_id", "size"),
            avg_1st_inn_score=("innings1_runs", "mean"),
            median_1st_inn_score=("innings1_runs", "median"),
            chase_win_pct=("chase_won", lambda s: 100.0 * s.mean()),
        )
        .reset_index()
    )
    total_m_season = matches.groupby("season").size().rename("total_matches").reset_index()
    season_df = season_deliv.merge(total_m_season, on="season").merge(season_m, on="season", how="left")
    season_df.to_csv(PROCESSED / "eda_by_season.csv", index=False)

    # 4. Venue analysis
    venue_deliv = agg_metrics(deliv, ["venue"])
    venue_m = (
        valid_m.groupby("venue")
        .agg(
            completed_non_dls_matches=("match_id", "size"),
            avg_1st_inn_score=("innings1_runs", "mean"),
            chase_win_pct=("chase_won", lambda s: 100.0 * s.mean()),
        )
        .reset_index()
    )
    venue_total = matches.groupby("venue").size().rename("total_matches").reset_index()
    venue_df = (
        venue_deliv.merge(venue_total, on="venue")
        .merge(venue_m, on="venue", how="left")
        .sort_values("total_matches", ascending=False)
    )
    venue_df.to_csv(PROCESSED / "eda_by_venue.csv", index=False)

    # --- Plots ---
    # Plot 1: Phase x Innings
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    sns.barplot(data=phase_inn, x="phase", y="run_rate", hue="innings", ax=axes[0], palette="Set2")
    axes[0].set_title("Run Rate by Phase & Innings")
    axes[0].set_ylabel("Runs per Over")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=15)

    sns.barplot(data=phase_inn, x="phase", y="wickets_per_over", hue="innings", ax=axes[1], palette="Set2")
    axes[1].set_title("Wickets per Over by Phase & Innings")
    axes[1].set_ylabel("Wickets per Over")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=15)

    sns.barplot(data=phase_inn, x="phase", y="dot_pct", hue="innings", ax=axes[2], palette="Set2")
    axes[2].set_title("Dot Ball % by Phase & Innings")
    axes[2].set_ylabel("Dot Balls (% of Legal Balls)")
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_phase_innings.png", dpi=160)
    plt.close(fig)

    # Plot 2: Season trends
    fig, ax1 = plt.subplots(figsize=(13, 5))
    ax1.plot(season_df["season"], season_df["avg_1st_inn_score"], marker="o", linewidth=2.2, color="#1f77b4", label="Avg 1st Innings Score")
    ax1.set_xlabel("IPL Season")
    ax1.set_ylabel("Avg 1st Innings Score (Non-DLS)", color="#1f77b4")
    ax1.set_xticks(season_df["season"])
    ax1.tick_params(axis="x", rotation=45)
    ax2 = ax1.twinx()
    ax2.plot(season_df["season"], season_df["run_rate"], marker="s", linestyle="--", color="#d62728", label="Overall Run Rate")
    ax2.set_ylabel("Overall Run Rate (RPO)", color="#d62728")
    ax1.set_title("IPL Scoring Evolution Across Seasons (2008–2026)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_season_trends.png", dpi=160)
    plt.close(fig)

    # Plot 3: Top 15 venues
    top_v = venue_df[venue_df["completed_non_dls_matches"] >= 15].head(15).sort_values("avg_1st_inn_score", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    axes[0].barh(top_v["venue"], top_v["avg_1st_inn_score"], color="#2a9d8f")
    axes[0].set_title("Avg 1st Innings Score (Venues >= 15 Non-DLS Matches)")
    axes[0].set_xlabel("Average 1st Innings Runs")

    axes[1].barh(top_v["venue"], top_v["chase_win_pct"], color="#e76f51")
    axes[1].axvline(50.0, color="black", linestyle="--", linewidth=1)
    axes[1].set_title("Chasing Team Win % by Venue")
    axes[1].set_xlabel("Chase Win %")
    axes[1].set_yticks([])
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_top_venues.png", dpi=160)
    plt.close(fig)

    # Plot 4: Over-by-over run rate & wicket rate
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for inn_val, lbl in [(1, "1st Innings"), (2, "2nd Innings")]:
        sub = over_inn[over_inn["innings"] == inn_val]
        axes[0].plot(sub["over_display"], sub["run_rate"], marker="o", label=lbl)
        axes[1].plot(sub["over_display"], sub["wickets_per_over"], marker="o", label=lbl)
    axes[0].set_title("Run Rate Over-by-Over (Overs 1–20)")
    axes[0].set_xlabel("Over")
    axes[0].set_ylabel("Runs per Over")
    axes[0].set_xticks(range(1, 21))
    axes[0].legend()

    axes[1].set_title("Wickets per Over (Overs 1–20)")
    axes[1].set_xlabel("Over")
    axes[1].set_ylabel("Wickets per Over")
    axes[1].set_xticks(range(1, 21))
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_over_profile.png", dpi=160)
    plt.close(fig)

    # Write concise Phase 3 markdown summary with exact observed numbers
    top_row = top_v.sort_values("avg_1st_inn_score", ascending=False).iloc[0]
    low_row = top_v.sort_values("avg_1st_inn_score", ascending=True).iloc[0]
    summary = {
        "phase_inn": phase_inn[["innings", "phase", "run_rate", "economy_rate", "wickets_per_over", "dot_pct", "boundary_pct"]].round(3).to_dict(orient="records"),
        "highest_scoring_season": season_df.sort_values("avg_1st_inn_score", ascending=False).iloc[0][["season", "avg_1st_inn_score", "run_rate"]].astype(float).round(2).to_dict(),
        "lowest_scoring_season": season_df.sort_values("avg_1st_inn_score", ascending=True).iloc[0][["season", "avg_1st_inn_score", "run_rate"]].astype(float).round(2).to_dict(),
        "top_venue_scoring": {
            "venue": str(top_row["venue"]),
            "avg_1st_inn_score": round(float(top_row["avg_1st_inn_score"]), 2),
            "chase_win_pct": round(float(top_row["chase_win_pct"]), 2),
            "total_matches": int(top_row["total_matches"]),
        },
        "lowest_venue_scoring": {
            "venue": str(low_row["venue"]),
            "avg_1st_inn_score": round(float(low_row["avg_1st_inn_score"]), 2),
            "chase_win_pct": round(float(low_row["chase_win_pct"]), 2),
            "total_matches": int(low_row["total_matches"]),
        },
    }
    with open(PROCESSED / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    md_lines = [
        "# Phase 3: Exploratory Data Analysis (EDA)",
        "",
        f"Analyzed **{len(matches):,} IPL matches** and **{len(deliv):,} regular deliveries** across **{matches['season'].nunique()} seasons ({matches['season'].min()}–{matches['season'].max()})**.",
        "",
        "## 1. Phase & Innings Breakdown",
        "",
        "| Innings | Phase | Run Rate | Economy | Wickets/Over | Dot % | Boundary % |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary["phase_inn"]:
        md_lines.append(
            f"| {r['innings']} | {r['phase']} | {r['run_rate']:.2f} | {r['economy_rate']:.2f} | {r['wickets_per_over']:.3f} | {r['dot_pct']:.1f}% | {r['boundary_pct']:.1f}% |"
        )
    md_lines += [
        "",
        "## 2. Season & Venue Highlights",
        f"- **Highest-scoring IPL season (avg 1st-inn non-DLS):** {int(summary['highest_scoring_season']['season'])} ({summary['highest_scoring_season']['avg_1st_inn_score']:.2f} runs, RR {summary['highest_scoring_season']['run_rate']:.2f})",
        f"- **Lowest-scoring IPL season (avg 1st-inn non-DLS):** {int(summary['lowest_scoring_season']['season'])} ({summary['lowest_scoring_season']['avg_1st_inn_score']:.2f} runs, RR {summary['lowest_scoring_season']['run_rate']:.2f})",
        f"- **Highest-scoring major venue (>=15 non-DLS matches):** {summary['top_venue_scoring']['venue']} (avg 1st inn: {summary['top_venue_scoring']['avg_1st_inn_score']:.2f}, chase win%: {summary['top_venue_scoring']['chase_win_pct']:.1f}%)",
        f"- **Lowest-scoring major venue (>=15 non-DLS matches):** {summary['lowest_venue_scoring']['venue']} (avg 1st inn: {summary['lowest_venue_scoring']['avg_1st_inn_score']:.2f}, chase win%: {summary['lowest_venue_scoring']['chase_win_pct']:.1f}%)",
        "",
        "## 3. Generated Charts",
        "- `reports/figures/eda_phase_innings.png`",
        "- `reports/figures/eda_season_trends.png`",
        "- `reports/figures/eda_top_venues.png`",
        "- `reports/figures/eda_over_profile.png`",
    ]
    (ROOT / "reports" / "phase3_eda.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
