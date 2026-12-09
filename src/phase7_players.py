"""
Phase 7: Player Pressure & Clutch Analysis (Batters & Bowlers)
Computes:
  - Low/Medium (PI < 50) vs High/Extreme (PI >= 50) pressure splits
  - Stability Score (0-100) and Clutch Score with strict minimum-balls rules
  - Year-over-Year (Season t vs t+1) repeatability correlations (Pearson & Spearman)
Outputs CSVs in data/processed/, figures in reports/figures/, and reports/phase7_players.md.
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")

MIN_BAT_LOW = 150
MIN_BAT_HIGH = 150
MIN_BOWL_LOW = 150
MIN_BOWL_HIGH = 150

MIN_SEASON_LOW = 60
MIN_SEASON_HIGH = 30


def minmax(s: pd.Series) -> pd.Series:
    lo, hi = s.min(), s.max()
    if hi - lo <= 1e-9:
        return pd.Series(0.5, index=s.index)
    return (s - lo) / (hi - lo)


def zscore(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    if sd <= 1e-9:
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / sd


def compute_batter_table(df: pd.DataFrame, group_cols: list[str], id_col: str = "batter_id", name_col: str = "batter") -> pd.DataFrame:
    sub = df.copy()
    sub["regime"] = np.where(sub["pressure_index"] >= 50.0, "high", "low")
    sub["is_batter_dismissed"] = (sub["player_out_id"] == sub[id_col]).astype(int)

    agg = (
        sub.groupby(group_cols + ["regime"], observed=True)
        .agg(
            runs=("runs_batter", "sum"),
            balls=("is_batter_ball", "sum"),
            outs=("is_batter_dismissed", "sum"),
            dots=("is_batter_dot", "sum"),
            boundaries=("is_boundary", "sum"),
        )
        .reset_index()
    )
    piv = agg.pivot(index=group_cols, columns="regime", values=["runs", "balls", "outs", "dots", "boundaries"]).fillna(0)
    piv.columns = [f"{r}_{m}" for m, r in piv.columns]
    res = piv.reset_index()

    for reg in ("low", "high"):
        if f"{reg}_balls" not in res.columns:
            for m in ("runs", "balls", "outs", "dots", "boundaries"):
                res[f"{reg}_{m}"] = 0.0
        res[f"{reg}_sr"] = np.where(res[f"{reg}_balls"] > 0, 100.0 * res[f"{reg}_runs"] / res[f"{reg}_balls"], np.nan)
        res[f"{reg}_avg"] = np.where(res[f"{reg}_outs"] > 0, res[f"{reg}_runs"] / res[f"{reg}_outs"], res[f"{reg}_runs"])
        res[f"{reg}_dot_pct"] = np.where(res[f"{reg}_balls"] > 0, 100.0 * res[f"{reg}_dots"] / res[f"{reg}_balls"], np.nan)
        res[f"{reg}_boundary_pct"] = np.where(res[f"{reg}_balls"] > 0, 100.0 * res[f"{reg}_boundaries"] / res[f"{reg}_balls"], np.nan)

    res["total_balls"] = res["low_balls"] + res["high_balls"]
    res["total_runs"] = res["low_runs"] + res["high_runs"]
    res["sr_diff"] = res["high_sr"] - res["low_sr"]
    res["sr_ratio"] = res["high_sr"] / res["low_sr"].clip(lower=1.0)
    res["avg_diff"] = res["high_avg"] - res["low_avg"]
    return res


def compute_bowler_table(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    sub = df.copy()
    sub["regime"] = np.where(sub["pressure_index"] >= 50.0, "high", "low")

    agg = (
        sub.groupby(group_cols + ["regime"], observed=True)
        .agg(
            runs=("runs_bowler_conceded", "sum"),
            balls=("is_legal_ball", "sum"),
            wkts=("is_bowler_wicket", "sum"),
            dots=("is_dot_ball", "sum"),
            boundaries=("is_boundary", "sum"),
        )
        .reset_index()
    )
    piv = agg.pivot(index=group_cols, columns="regime", values=["runs", "balls", "wkts", "dots", "boundaries"]).fillna(0)
    piv.columns = [f"{r}_{m}" for m, r in piv.columns]
    res = piv.reset_index()

    for reg in ("low", "high"):
        if f"{reg}_balls" not in res.columns:
            for m in ("runs", "balls", "wkts", "dots", "boundaries"):
                res[f"{reg}_{m}"] = 0.0
        res[f"{reg}_econ"] = np.where(res[f"{reg}_balls"] > 0, 6.0 * res[f"{reg}_runs"] / res[f"{reg}_balls"], np.nan)
        res[f"{reg}_bowl_sr"] = np.where(res[f"{reg}_wkts"] > 0, res[f"{reg}_balls"] / res[f"{reg}_wkts"], np.nan)
        res[f"{reg}_dot_pct"] = np.where(res[f"{reg}_balls"] > 0, 100.0 * res[f"{reg}_dots"] / res[f"{reg}_balls"], np.nan)
        res[f"{reg}_wkt_rate"] = np.where(res[f"{reg}_balls"] > 0, 100.0 * res[f"{reg}_wkts"] / res[f"{reg}_balls"], np.nan)

    res["total_balls"] = res["low_balls"] + res["high_balls"]
    res["total_wkts"] = res["low_wkts"] + res["high_wkts"]
    res["econ_diff"] = res["high_econ"] - res["low_econ"]
    res["econ_ratio"] = res["low_econ"].clip(lower=1.0) / res["high_econ"].clip(lower=1.0)
    res["dot_pct_diff"] = res["high_dot_pct"] - res["low_dot_pct"]
    return res


def main() -> None:
    df = pd.read_csv(PROCESSED / "ipl_with_win_prob.csv")

    # --- 1. Career Batter Analysis ---
    bat_career = compute_batter_table(df, ["batter_id", "batter"])
    # Innings-level consistency under High Pressure (innings with >= 6 balls under PI >= 50)
    hp_bat_inn = (
        df[df["pressure_index"] >= 50.0]
        .groupby(["batter_id", "match_id"], as_index=False)
        .agg(runs=("runs_batter", "sum"), balls=("is_batter_ball", "sum"))
    )
    hp_bat_inn = hp_bat_inn[hp_bat_inn["balls"] >= 6].copy()
    hp_bat_inn["inn_sr"] = 100.0 * hp_bat_inn["runs"] / hp_bat_inn["balls"]
    bat_cv = (
        hp_bat_inn.groupby("batter_id")["inn_sr"]
        .agg(lambda s: float(s.std(ddof=0) / max(s.mean(), 1.0)) if len(s) >= 5 else np.nan)
        .rename("hp_sr_cv")
        .reset_index()
    )
    bat_career = bat_career.merge(bat_cv, on="batter_id", how="left")

    bat_elig = bat_career[(bat_career["low_balls"] >= MIN_BAT_LOW) & (bat_career["high_balls"] >= MIN_BAT_HIGH)].copy()
    bat_elig["hp_sr_cv"] = bat_elig["hp_sr_cv"].fillna(bat_elig["hp_sr_cv"].median())
    bat_elig["stability_score"] = (
        100.0
        * (
            0.55 * minmax(bat_elig["sr_ratio"].clip(0.6, 1.4))
            + 0.25 * minmax((bat_elig["high_avg"] / bat_elig["low_avg"].clip(lower=10.0)).clip(0.4, 1.8))
            + 0.20 * (1.0 - minmax(bat_elig["hp_sr_cv"].clip(0.2, 1.0)))
        )
    ).round(2)
    bat_elig["clutch_score"] = (
        0.50 * zscore(bat_elig["high_sr"])
        + 0.30 * zscore(bat_elig["sr_diff"])
        + 0.20 * zscore(bat_elig["high_avg"])
    ).round(3)
    bat_elig = bat_elig.sort_values("clutch_score", ascending=False).reset_index(drop=True)
    bat_elig["clutch_rank"] = np.arange(1, len(bat_elig) + 1)
    bat_elig.to_csv(PROCESSED / "player_batter_pressure_stats.csv", index=False)

    # --- 2. Career Bowler Analysis ---
    bowl_career = compute_bowler_table(df, ["bowler_id", "bowler"])
    hp_bowl_inn = (
        df[df["pressure_index"] >= 50.0]
        .groupby(["bowler_id", "match_id"], as_index=False)
        .agg(runs=("runs_bowler_conceded", "sum"), balls=("is_legal_ball", "sum"))
    )
    hp_bowl_inn = hp_bowl_inn[hp_bowl_inn["balls"] >= 6].copy()
    hp_bowl_inn["inn_econ"] = 6.0 * hp_bowl_inn["runs"] / hp_bowl_inn["balls"]
    bowl_cv = (
        hp_bowl_inn.groupby("bowler_id")["inn_econ"]
        .agg(lambda s: float(s.std(ddof=0) / max(s.mean(), 1.0)) if len(s) >= 5 else np.nan)
        .rename("hp_econ_cv")
        .reset_index()
    )
    bowl_career = bowl_career.merge(bowl_cv, on="bowler_id", how="left")

    bowl_elig = bowl_career[(bowl_career["low_balls"] >= MIN_BOWL_LOW) & (bowl_career["high_balls"] >= MIN_BOWL_HIGH)].copy()
    bowl_elig["hp_econ_cv"] = bowl_elig["hp_econ_cv"].fillna(bowl_elig["hp_econ_cv"].median())
    bowl_elig["stability_score"] = (
        100.0
        * (
            0.55 * minmax(bowl_elig["econ_ratio"].clip(0.5, 1.3))
            + 0.25 * minmax(bowl_elig["high_dot_pct"])
            + 0.20 * (1.0 - minmax(bowl_elig["hp_econ_cv"].clip(0.2, 1.0)))
        )
    ).round(2)
    bowl_elig["clutch_score"] = (
        0.45 * zscore(-bowl_elig["high_econ"])
        + 0.25 * zscore(-bowl_elig["econ_diff"])
        + 0.15 * zscore(bowl_elig["high_dot_pct"])
        + 0.15 * zscore(bowl_elig["high_wkt_rate"])
    ).round(3)
    bowl_elig = bowl_elig.sort_values("clutch_score", ascending=False).reset_index(drop=True)
    bowl_elig["clutch_rank"] = np.arange(1, len(bowl_elig) + 1)
    bowl_elig.to_csv(PROCESSED / "player_bowler_pressure_stats.csv", index=False)

    # --- 3. Season-to-Season Repeatability (YoY Correlation) ---
    bat_season = compute_batter_table(df, ["batter_id", "batter", "season"])
    bat_s_elig = bat_season[(bat_season["low_balls"] >= MIN_SEASON_LOW) & (bat_season["high_balls"] >= MIN_SEASON_HIGH)].copy()
    bat_yoy = bat_s_elig.merge(
        bat_s_elig.assign(season=bat_s_elig["season"] - 1),
        on=["batter_id", "batter", "season"],
        suffixes=("_t", "_t1"),
    )

    bowl_season = compute_bowler_table(df, ["bowler_id", "bowler", "season"])
    bowl_s_elig = bowl_season[(bowl_season["low_balls"] >= MIN_SEASON_LOW) & (bowl_season["high_balls"] >= MIN_SEASON_HIGH)].copy()
    bowl_yoy = bowl_s_elig.merge(
        bowl_s_elig.assign(season=bowl_s_elig["season"] - 1),
        on=["bowler_id", "bowler", "season"],
        suffixes=("_t", "_t1"),
    )

    yoy_rows = []
    for role, pair_df, metrics in [
        ("Batter", bat_yoy, [("low_sr", "Baseline Low-Pressure SR"), ("high_sr", "High-Pressure SR"), ("sr_diff", "Clutch SR Diff (High - Low)")]),
        ("Bowler", bowl_yoy, [("low_econ", "Baseline Low-Pressure Econ"), ("high_econ", "High-Pressure Econ"), ("econ_diff", "Clutch Econ Diff (High - Low)")]),
    ]:
        for col, label in metrics:
            sub = pair_df[[f"{col}_t", f"{col}_t1"]].dropna()
            r, p_r = pearsonr(sub[f"{col}_t"], sub[f"{col}_t1"])
            rho, p_rho = spearmanr(sub[f"{col}_t"], sub[f"{col}_t1"])
            yoy_rows.append({
                "role": role,
                "metric": col,
                "label": label,
                "n_season_pairs": int(len(sub)),
                "pearson_r": round(float(r), 4),
                "pearson_p": round(float(p_r), 5),
                "spearman_rho": round(float(rho), 4),
                "spearman_p": round(float(p_rho), 5),
            })

    yoy_df = pd.DataFrame(yoy_rows)
    yoy_df.to_csv(PROCESSED / "player_clutch_yoy_repeatability.csv", index=False)

    # --- Plots ---
    # Plot 1: Batter & Bowler Top-15 Clutch Rankings (Low vs High)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    top_b = bat_elig.head(15).iloc[::-1]
    y_pos = np.arange(len(top_b))
    axes[0].barh(y_pos - 0.18, top_b["low_sr"], height=0.35, label="Low/Med Pressure SR", color="#63b3ed")
    axes[0].barh(y_pos + 0.18, top_b["high_sr"], height=0.35, label="High/Extreme Pressure SR", color="#e53e3e")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(top_b["batter"])
    axes[0].set_xlabel("Strike Rate")
    axes[0].set_title(f"Top 15 Clutch Batters (min {MIN_BAT_LOW} Low & {MIN_BAT_HIGH} High Balls)")
    axes[0].legend()

    top_w = bowl_elig.head(15).iloc[::-1]
    y_pos2 = np.arange(len(top_w))
    axes[1].barh(y_pos2 - 0.18, top_w["low_econ"], height=0.35, label="Low/Med Pressure Econ", color="#68d391")
    axes[1].barh(y_pos2 + 0.18, top_w["high_econ"], height=0.35, label="High/Extreme Pressure Econ", color="#dd6b20")
    axes[1].set_yticks(y_pos2)
    axes[1].set_yticklabels(top_w["bowler"])
    axes[1].set_xlabel("Economy Rate (Lower is Better)")
    axes[1].set_title(f"Top 15 Clutch Bowlers (min {MIN_BOWL_LOW} Low & {MIN_BOWL_HIGH} High Balls)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "player_top_clutch_batters_bowlers.png", dpi=160)
    plt.close(fig)

    # Plot 2: YoY Repeatability Scatter (Baseline vs Clutch Differential)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.regplot(data=bat_yoy, x="sr_diff_t", y="sr_diff_t1", ax=axes[0], scatter_kws={"alpha": 0.45, "s": 28}, line_kws={"color": "#e53e3e"})
    r_bat = yoy_df.loc[yoy_df["metric"] == "sr_diff", "pearson_r"].iloc[0]
    axes[0].set_title(f"Batter Clutch SR Diff Repeatability (Season t vs t+1, r={r_bat:.3f})")
    axes[0].set_xlabel("Season t: High SR - Low SR")
    axes[0].set_ylabel("Season t+1: High SR - Low SR")

    sns.regplot(data=bowl_yoy, x="econ_diff_t", y="econ_diff_t1", ax=axes[1], scatter_kws={"alpha": 0.45, "s": 28}, line_kws={"color": "#2b6cb0"})
    r_bowl = yoy_df.loc[yoy_df["metric"] == "econ_diff", "pearson_r"].iloc[0]
    axes[1].set_title(f"Bowler Clutch Econ Diff Repeatability (Season t vs t+1, r={r_bowl:.3f})")
    axes[1].set_xlabel("Season t: High Econ - Low Econ")
    axes[1].set_ylabel("Season t+1: High Econ - Low Econ")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "player_clutch_yoy_repeatability.png", dpi=160)
    plt.close(fig)

    summary = {
        "eligible_batters": int(len(bat_elig)),
        "eligible_bowlers": int(len(bowl_elig)),
        "top10_batters": bat_elig.head(10)[["clutch_rank", "batter", "low_sr", "high_sr", "sr_diff", "high_avg", "stability_score", "clutch_score"]].round(2).to_dict(orient="records"),
        "top10_bowlers": bowl_elig.head(10)[["clutch_rank", "bowler", "low_econ", "high_econ", "econ_diff", "high_dot_pct", "stability_score", "clutch_score"]].round(2).to_dict(orient="records"),
        "yoy_repeatability": yoy_rows,
    }
    with open(PROCESSED / "phase7_players_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    md = [
        "# Phase 7: Player Pressure Analysis (Batters & Bowlers)",
        "",
        f"- **Eligibility rule (career):** >= {MIN_BAT_LOW} Low/Med balls AND >= {MIN_BAT_HIGH} High/Extreme balls ({len(bat_elig)} batters, {len(bowl_elig)} bowlers qualified).",
        f"- **Eligibility rule (YoY repeatability):** >= {MIN_SEASON_LOW} Low/Med balls AND >= {MIN_SEASON_HIGH} High/Extreme balls in consecutive seasons ($t$ and $t+1$).",
        "",
        "## 1. Top 10 Clutch Batters",
        "",
        "| Rank | Batter | Low SR | High SR | SR Diff | High Avg | Stability (0-100) | Clutch Score |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["top10_batters"]:
        md.append(f"| {r['clutch_rank']} | {r['batter']} | {r['low_sr']:.1f} | {r['high_sr']:.1f} | {r['sr_diff']:+.1f} | {r['high_avg']:.1f} | {r['stability_score']:.1f} | {r['clutch_score']:.2f} |")
    md += [
        "",
        "## 2. Top 10 Clutch Bowlers",
        "",
        "| Rank | Bowler | Low Econ | High Econ | Econ Diff | High Dot% | Stability (0-100) | Clutch Score |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["top10_bowlers"]:
        md.append(f"| {r['clutch_rank']} | {r['bowler']} | {r['low_econ']:.2f} | {r['high_econ']:.2f} | {r['econ_diff']:+.2f} | {r['high_dot_pct']:.1f}% | {r['stability_score']:.1f} | {r['clutch_score']:.2f} |")
    md += [
        "",
        "## 3. Season-to-Season Repeatability (Does Clutch Performance Repeat?)",
        "",
        "| Role | Metric | Season Pairs | Pearson r | p-value | Spearman ρ | p-value |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in yoy_rows:
        md.append(f"| {r['role']} | {r['label']} | {r['n_season_pairs']} | {r['pearson_r']:.4f} | {r['pearson_p']:.4f} | {r['spearman_rho']:.4f} | {r['spearman_p']:.4f} |")
    (ROOT / "reports" / "phase7_players.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
