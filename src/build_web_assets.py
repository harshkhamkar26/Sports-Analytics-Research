"""
Builds data JSON and figure assets for the static Vercel showcase in web/.
Exports exact fitted LogisticRegression weights (for Innings 2 live browser inference)
and verified tables from Phases 2-8.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIG_SRC = ROOT / "reports" / "figures"
WEB_DIR = ROOT / "web"
WEB_DATA = WEB_DIR / "data"
WEB_FIGS = WEB_DIR / "figures"
WEB_DATA.mkdir(parents=True, exist_ok=True)
WEB_FIGS.mkdir(parents=True, exist_ok=True)


def main() -> None:
    # Copy figures
    for png in sorted(FIG_SRC.glob("*.png")):
        shutil.copy2(png, WEB_FIGS / png.name)

    # Export exact Innings 2 LogisticRegression parameters for client-side live calculator
    art2 = joblib.load(MODELS_DIR / "win_prob_inn2.joblib")
    pipe2 = art2["model"]
    scaler = pipe2.named_steps["scaler"]
    clf = pipe2.named_steps["clf"]

    # Also fit a quick Innings 1 LR mirror on <=2023 so Innings 1 works identically in static JS
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from phase6_models import INN1_FEATURES

    df = pd.read_csv(PROCESSED / "ipl_with_win_prob.csv")
    inn1_tr = df[(df["innings"] == 1) & (df["season"] <= 2023) & (df["batting_team_won"].notna())].copy()
    pipe1_lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42))])
    pipe1_lr.fit(inn1_tr[INN1_FEATURES].to_numpy(dtype=float), inn1_tr["batting_team_won"].astype(int).to_numpy())

    payload = {
        "validation": json.loads((PROCESSED / "data_validation_report.json").read_text(encoding="utf-8")),
        "eda": json.loads((PROCESSED / "eda_summary.json").read_text(encoding="utf-8")),
        "pressure": json.loads((PROCESSED / "phase5_pressure_summary.json").read_text(encoding="utf-8")),
        "models": json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8")),
        "players": json.loads((PROCESSED / "phase7_players_summary.json").read_text(encoding="utf-8")),
        "advanced": json.loads((PROCESSED / "phase8_advanced_summary.json").read_text(encoding="utf-8")),
        "top_batters": pd.read_csv(PROCESSED / "cluster_batters.csv").head(20)[
            ["clutch_rank", "batter", "archetype", "total_balls", "low_sr", "high_sr", "sr_diff", "high_avg", "stability_score", "clutch_score"]
        ].round(2).to_dict(orient="records"),
        "top_bowlers": pd.read_csv(PROCESSED / "cluster_bowlers.csv").head(20)[
            ["clutch_rank", "bowler", "archetype", "total_balls", "low_econ", "high_econ", "econ_diff", "high_dot_pct", "stability_score", "clutch_score"]
        ].round(2).to_dict(orient="records"),
        "lr_inn1": {
            "features": INN1_FEATURES,
            "mean": pipe1_lr.named_steps["scaler"].mean_.tolist(),
            "scale": pipe1_lr.named_steps["scaler"].scale_.tolist(),
            "coef": pipe1_lr.named_steps["clf"].coef_[0].tolist(),
            "intercept": float(pipe1_lr.named_steps["clf"].intercept_[0]),
        },
        "lr_inn2": {
            "features": art2["features"],
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "coef": clf.coef_[0].tolist(),
            "intercept": float(clf.intercept_[0]),
        },
    }
    (WEB_DATA / "showcase_data.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Exported web/data/showcase_data.json and", len(list(WEB_FIGS.glob("*.png"))), "figures")


if __name__ == "__main__":
    main()
