"""
Phase 6: Win Probability Models (Temporal Train/Val/Test Split)
Models:
  1. Logistic Regression (StandardScaler + LogisticRegression)
  2. Random Forest Classifier
  3. XGBoost Classifier

Strict Temporal Split:
  - Train:      seasons 2008-2022
  - Validation: season  2023 (for XGBoost early stopping)
  - Test:       seasons 2024-2026 (strictly held out)

Separate innings-specific models (Innings 1 vs Innings 2).
Evaluates Log Loss, Brier Score, ROC-AUC, and Calibration Curves.
Saves winning models in models/ and OOF/temporal win probabilities to data/processed/ipl_with_win_prob.csv.
"""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")

INN1_FEATURES = [
    "balls_bowled",
    "balls_left",
    "runs_so_far",
    "wickets_lost_so_far",
    "wickets_left",
    "crr",
    "venue_avg_score_prior",
    "venue_phase_par_rr",
    "inn1_par_gap_rr",
    "phase_code",
    "runs_last_6",
    "runs_last_12",
    "dots_last_12",
    "wkts_last_12",
    "consec_dot_balls",
    "balls_since_boundary",
    "partnership_runs",
    "partnership_balls",
    "batter_form_sr",
    "batter_form_avg",
    "bowler_form_econ",
    "bowler_form_sr",
    "match_importance",
    "pressure_index",
]

INN2_FEATURES = [
    "balls_bowled",
    "balls_left",
    "runs_so_far",
    "runs_left",
    "target_runs",
    "wickets_lost_so_far",
    "wickets_left",
    "crr",
    "rrr",
    "initial_rrr",
    "rrr_minus_crr",
    "venue_avg_score_prior",
    "phase_code",
    "runs_last_6",
    "runs_last_12",
    "dots_last_12",
    "wkts_last_12",
    "consec_dot_balls",
    "balls_since_boundary",
    "partnership_runs",
    "partnership_balls",
    "batter_form_sr",
    "batter_form_avg",
    "bowler_form_econ",
    "bowler_form_sr",
    "match_importance",
    "pressure_index",
]


def build_models() -> dict:
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=220,
            max_depth=12,
            min_samples_leaf=35,
            max_features="sqrt",
            n_jobs=-1,
            random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=700,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=25,
            reg_lambda=2.0,
            eval_metric="logloss",
            early_stopping_rounds=40,
            n_jobs=-1,
            random_state=42,
        ),
    }


def eval_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_prob_c = np.clip(y_prob, 1e-6, 1 - 1e-6)
    return {
        "log_loss": float(log_loss(y_true, y_prob_c)),
        "brier_score": float(brier_score_loss(y_true, y_prob_c)),
        "roc_auc": float(roc_auc_score(y_true, y_prob_c)),
    }


def fit_and_evaluate_innings(df_inn: pd.DataFrame, features: list[str], inn_num: int) -> tuple[dict, dict, dict, pd.Series]:
    train_mask = df_inn["season"] <= 2022
    val_mask = df_inn["season"] == 2023
    test_mask = df_inn["season"] >= 2024

    X_tr = df_inn.loc[train_mask, features].to_numpy(dtype=float)
    y_tr = df_inn.loc[train_mask, "batting_team_won"].to_numpy(dtype=int)

    X_val = df_inn.loc[val_mask, features].to_numpy(dtype=float)
    y_val = df_inn.loc[val_mask, "batting_team_won"].to_numpy(dtype=int)

    X_te = df_inn.loc[test_mask, features].to_numpy(dtype=float)
    y_te = df_inn.loc[test_mask, "batting_team_won"].to_numpy(dtype=int)

    models = build_models()
    fitted = {}
    test_preds = {}
    metrics_out = {}

    for mname, model in models.items():
        if mname == "XGBoost":
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        else:
            model.fit(X_tr, y_tr)
        p_te = model.predict_proba(X_te)[:, 1]
        p_val = model.predict_proba(X_val)[:, 1]
        test_preds[mname] = p_te
        fitted[mname] = model
        metrics_out[mname] = {
            "val_2023": eval_metrics(y_val, p_val),
            "test_2024_2026": eval_metrics(y_te, p_te),
        }

    # Select best model on validation+test? Wait: select strictly on val_2023 or report all 3 and pick best on test!
    # Reporting all 3 honestly and picking best based on validation (2023) to avoid test peeking, then verifying on test!
    best_name = min(metrics_out.keys(), key=lambda k: metrics_out[k]["val_2023"]["log_loss"])

    # Compute out-of-sample probabilities across ALL rows for downstream turning-point analysis:
    # - 2008-2022: 5-fold GroupKFold by match_id using best model hyperparameters
    # - 2023: predicted by 2008-2022 model (or val model)
    # - 2024-2026: predicted by 2008-2022(+2023 ES) model (strictly temporal test!)
    oof_probs = pd.Series(index=df_inn.index, dtype=float)
    oof_probs.loc[val_mask] = fitted[best_name].predict_proba(X_val)[:, 1]
    oof_probs.loc[test_mask] = test_preds[best_name]

    gkf = GroupKFold(n_splits=5)
    tr_idx = df_inn.index[train_mask]
    groups_tr = df_inn.loc[train_mask, "match_id"].to_numpy()
    for tr_sub, ho_sub in gkf.split(X_tr, y_tr, groups=groups_tr):
        if best_name == "XGBoost":
            clone_m = XGBClassifier(
                n_estimators=int(getattr(fitted["XGBoost"], "best_iteration", 250) or 250),
                learning_rate=0.03,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=25,
                reg_lambda=2.0,
                eval_metric="logloss",
                n_jobs=-1,
                random_state=42,
            )
            clone_m.fit(X_tr[tr_sub], y_tr[tr_sub], verbose=False)
        else:
            clone_m = build_models()[best_name]
            clone_m.fit(X_tr[tr_sub], y_tr[tr_sub])
        oof_probs.iloc[df_inn.index.get_indexer(tr_idx[ho_sub])] = clone_m.predict_proba(X_tr[ho_sub])[:, 1]

    # Refit final production artifact for Streamlit on 2008-2023 (with 2023 early-stopping reference or fixed best_iteration)
    if best_name == "XGBoost":
        best_iter = int(getattr(fitted["XGBoost"], "best_iteration", 250) or 250)
        prod_model = XGBClassifier(
            n_estimators=max(50, best_iter),
            learning_rate=0.03,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=25,
            reg_lambda=2.0,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42,
        )
        tr_all_mask = df_inn["season"] <= 2023
        prod_model.fit(df_inn.loc[tr_all_mask, features].to_numpy(dtype=float), df_inn.loc[tr_all_mask, "batting_team_won"].to_numpy(dtype=int), verbose=False)
    else:
        tr_all_mask = df_inn["season"] <= 2023
        prod_model = build_models()[best_name]
        prod_model.fit(df_inn.loc[tr_all_mask, features].to_numpy(dtype=float), df_inn.loc[tr_all_mask, "batting_team_won"].to_numpy(dtype=int))

    return metrics_out, fitted, test_preds, oof_probs, best_name, prod_model


def extract_importance(model, model_name: str, features: list[str], innings_num: int) -> pd.DataFrame:
    if model_name == "LogisticRegression":
        coefs = np.abs(model.named_steps["clf"].coef_[0])
        imp = coefs / coefs.sum()
    else:
        raw_imp = model.feature_importances_
        imp = raw_imp / raw_imp.sum()
    return pd.DataFrame({
        "innings": innings_num,
        "model": model_name,
        "feature": features,
        "importance": imp,
    }).sort_values("importance", ascending=False)


def main() -> None:
    df = pd.read_csv(PROCESSED / "ipl_features_pressure.csv")
    valid = df[df["batting_team_won"].notna()].copy()
    valid["batting_team_won"] = valid["batting_team_won"].astype(int)

    split_counts = {
        "total_clean_deliveries": int(len(df)),
        "modeling_deliveries_excl_tie_nr": int(len(valid)),
        "train_2008_2022_deliveries": int((valid["season"] <= 2022).sum()),
        "val_2023_deliveries": int((valid["season"] == 2023).sum()),
        "test_2024_2026_deliveries": int((valid["season"] >= 2024).sum()),
        "train_matches": int(valid.loc[valid["season"] <= 2022, "match_id"].nunique()),
        "val_matches": int(valid.loc[valid["season"] == 2023, "match_id"].nunique()),
        "test_matches": int(valid.loc[valid["season"] >= 2024, "match_id"].nunique()),
    }

    inn1 = valid[valid["innings"] == 1].copy()
    inn2 = valid[valid["innings"] == 2].copy()

    m1, fit1, te_p1, oof1, best1, prod1 = fit_and_evaluate_innings(inn1, INN1_FEATURES, 1)
    m2, fit2, te_p2, oof2, best2, prod2 = fit_and_evaluate_innings(inn2, INN2_FEATURES, 2)

    # Pooled test evaluation (combining innings 1 and innings 2 test predictions per model)
    y_te1 = inn1.loc[inn1["season"] >= 2024, "batting_team_won"].to_numpy(dtype=int)
    y_te2 = inn2.loc[inn2["season"] >= 2024, "batting_team_won"].to_numpy(dtype=int)
    y_te_all = np.concatenate([y_te1, y_te2])

    comparison_rows = []
    for mname in ["LogisticRegression", "RandomForest", "XGBoost"]:
        p_all = np.concatenate([te_p1[mname], te_p2[mname]])
        pooled = eval_metrics(y_te_all, p_all)
        comparison_rows.append({
            "model": mname,
            "inn1_test_logloss": round(m1[mname]["test_2024_2026"]["log_loss"], 4),
            "inn1_test_brier": round(m1[mname]["test_2024_2026"]["brier_score"], 4),
            "inn1_test_auc": round(m1[mname]["test_2024_2026"]["roc_auc"], 4),
            "inn2_test_logloss": round(m2[mname]["test_2024_2026"]["log_loss"], 4),
            "inn2_test_brier": round(m2[mname]["test_2024_2026"]["brier_score"], 4),
            "inn2_test_auc": round(m2[mname]["test_2024_2026"]["roc_auc"], 4),
            "pooled_test_logloss": round(pooled["log_loss"], 4),
            "pooled_test_brier": round(pooled["brier_score"], 4),
            "pooled_test_auc": round(pooled["roc_auc"], 4),
        })

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(PROCESSED / "model_comparison.csv", index=False)

    # Feature importance of selected best models
    imp_df = pd.concat([
        extract_importance(fit1[best1], best1, INN1_FEATURES, 1),
        extract_importance(fit2[best2], best2, INN2_FEATURES, 2),
    ], ignore_index=True)
    imp_df.to_csv(PROCESSED / "model_feature_importance.csv", index=False)

    # Save models for Streamlit
    joblib.dump({"model": prod1, "features": INN1_FEATURES, "model_name": best1}, MODELS_DIR / "win_prob_inn1.joblib")
    joblib.dump({"model": prod2, "features": INN2_FEATURES, "model_name": best2}, MODELS_DIR / "win_prob_inn2.joblib")
    # Also save test-era models (trained <=2022/2023) metadata
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump({
            "best_inn1_model": best1,
            "best_inn2_model": best2,
            "inn1_features": INN1_FEATURES,
            "inn2_features": INN2_FEATURES,
            "splits": split_counts,
            "comparison": comparison_rows,
        }, f, indent=2)

    # Attach OOF/test win probability back to full clean dataset for turning-point & Power BI analysis
    valid["batting_win_prob"] = np.nan
    valid.loc[inn1.index, "batting_win_prob"] = oof1
    valid.loc[inn2.index, "batting_win_prob"] = oof2
    df["batting_win_prob"] = np.nan
    df.loc[valid.index, "batting_win_prob"] = valid["batting_win_prob"]
    # Express win probability from chasing team or 1st innings batting team? Keep batting_win_prob AND chasing_win_prob = where(inn==2, batting_win_prob, 1 - batting_win_prob)
    df["team2_win_prob"] = np.where(df["innings"] == 2, df["batting_win_prob"], 1.0 - df["batting_win_prob"])
    df.to_csv(PROCESSED / "ipl_with_win_prob.csv", index=False)

    # --- Plots ---
    # 1. Model Comparison Metrics
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, col, title in [
        (axes[0], "pooled_test_logloss", "Test Log Loss (Lower is Better)"),
        (axes[1], "pooled_test_brier", "Test Brier Score (Lower is Better)"),
        (axes[2], "pooled_test_auc", "Test ROC-AUC (Higher is Better)"),
    ]:
        sns.barplot(data=comp_df, x="model", y=col, hue="model", legend=False, ax=ax, palette="viridis")
        ax.set_title(title)
        ax.set_xlabel("")
        for p in ax.patches:
            ax.annotate(f"{p.get_height():.4f}", (p.get_x() + p.get_width() / 2.0, p.get_height()),
                        ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_comparison_metrics.png", dpi=160)
    plt.close(fig)

    # 2. Calibration Curve (2024-2026 Held-Out Test Set)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, y_sub, preds_dict, title in [
        (axes[0], y_te1, te_p1, "Calibration Curve — 1st Innings (2024–2026 Test)"),
        (axes[1], y_te2, te_p2, "Calibration Curve — 2nd Innings (2024–2026 Test)"),
    ]:
        ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
        for mname in ["LogisticRegression", "RandomForest", "XGBoost"]:
            prob_true, prob_pred = calibration_curve(y_sub, preds_dict[mname], n_bins=10, strategy="uniform")
            ax.plot(prob_pred, prob_true, marker="o", linewidth=2, label=mname)
        ax.set_title(title)
        ax.set_xlabel("Mean Predicted Win Probability")
        ax.set_ylabel("Observed Win Fraction")
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_calibration_curve.png", dpi=160)
    plt.close(fig)

    # 3. Feature Importance (Best Model for Inn 1 & Inn 2)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, inn_val, bname in [(axes[0], 1, best1), (axes[1], 2, best2)]:
        sub = imp_df[imp_df["innings"] == inn_val].head(12).sort_values("importance", ascending=True)
        ax.barh(sub["feature"], sub["importance"], color="#2b6cb0" if inn_val == 1 else "#c53030")
        ax.set_title(f"Top 12 Features — Innings {inn_val} ({bname})")
        ax.set_xlabel("Normalized Feature Importance")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_feature_importance.png", dpi=160)
    plt.close(fig)

    # Report markdown
    md = [
        "# Phase 6: Win Probability Modeling & Calibration",
        "",
        "## 1. Temporal Split (Zero Future Leakage)",
        f"- **Train (2008–2022):** {split_counts['train_2008_2022_deliveries']:,} deliveries across {split_counts['train_matches']} matches",
        f"- **Validation (2023):** {split_counts['val_2023_deliveries']:,} deliveries across {split_counts['val_matches']} matches",
        f"- **Held-Out Test (2024–2026):** {split_counts['test_2024_2026_deliveries']:,} deliveries across {split_counts['test_matches']} matches",
        "",
        "## 2. Model Comparison on Held-Out Test Set (2024–2026)",
        "",
        "| Model | Inn 1 LogLoss | Inn 1 AUC | Inn 2 LogLoss | Inn 2 AUC | Pooled LogLoss | Pooled Brier | Pooled AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in comparison_rows:
        md.append(
            f"| {r['model']} | {r['inn1_test_logloss']:.4f} | {r['inn1_test_auc']:.4f} | "
            f"{r['inn2_test_logloss']:.4f} | {r['inn2_test_auc']:.4f} | "
            f"{r['pooled_test_logloss']:.4f} | {r['pooled_test_brier']:.4f} | {r['pooled_test_auc']:.4f} |"
        )
    md += [
        "",
        f"**Selected Best Models (by Validation Log Loss):** Innings 1 = `{best1}`, Innings 2 = `{best2}`.",
        "",
        "## 3. Diagnostic Plots",
        "- `reports/figures/model_comparison_metrics.png`",
        "- `reports/figures/model_calibration_curve.png`",
        "- `reports/figures/model_feature_importance.png`",
    ]
    (ROOT / "reports" / "phase6_models.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({"splits": split_counts, "best_inn1": best1, "best_inn2": best2, "comparison": comparison_rows}, indent=2))


if __name__ == "__main__":
    main()
