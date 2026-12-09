# Project Progress Tracker — Pressure-Based IPL Performance Analytics

**Last Updated:** 2026-12-09  
**Workspace:** `c:\Users\Harsh\OneDrive - Universal Ai University\Desktop\sports_Analyitcs_research_project`

## Environment Snapshot (Verified)
- Python: `3.14.7` (`.venv\` stored in workspace, `--system-site-packages`)
- Verified Python stack: `pandas 3.0.6`, `numpy 2.5.3`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `scikit-learn 1.9.1`, `xgboost 3.4.1`, `jupyter`, `streamlit 1.64.0`
- External tools verified: `git 2.56.0`, `gh 2.106.1`, `Microsoft.MicrosoftPowerBIDesktop 2.160.1233.0`

## Phase Status

| Phase | Name | Status | Key Artifacts | Notes |
|---|---|---|---|---|
| 0 | Tool Audit & Setup | Done | `.venv/`, `requirements.txt`, `progress.md` | All stack libraries, `gh`, and Power BI Desktop installed |
| 1 | Planning | Done | `reports/phase1_planning.md` | Literature review, gaps, RQs, success measures |
| 2 | Data | Done | `src/phase2_data.py`, `reports/data_dictionary.md` | 1,243 IPL matches, 295,557 regular balls, 175 SO balls |
| 3 | EDA | Done | `src/phase3_eda.py`, `reports/phase3_eda.md`, 4 charts | Phase, innings, season (2008–2026), and 36 venues |
| 4 | Features | Done | `src/phase4_features.py` | 91 strict pre-ball features; leakage assertions passed |
| 5 | Pressure Index | Done | `src/phase5_pressure_index.py`, `reports/phase5_pressure_index.md` | 0–100 dual-innings formula; empirical & sensitivity checked |
| 6 | Models | Done | `src/phase6_models.py`, `models/win_prob_*.joblib`, `reports/phase6_models.md` | LR best on 2024–2026 test (LogLoss 0.5179, AUC 0.8155) |
| 7 | Player Analysis | Done | `src/phase7_players.py`, `reports/phase7_players.md` | 85 batters, 111 bowlers; YoY repeatability checked |
| 8 | Advanced Analysis | Done | `src/phase8_advanced.py`, `reports/phase8_advanced.md` | K-Means, Pace/Spin (99.26% cov), Momentum, Turning Points, 662-match BBL |
| 9 | Power BI Dashboard | Done | `dashboard/pbi_data/*.csv`, `dax_measures.dax`, `POWER_BI_BUILD_GUIDE.md` | Star schema + DAX + 7-page guide with 5 global slicers |
| 10 | Streamlit App | Done | `app/streamlit_app.py` | Live Pressure & Win Prob simulator + explorer verified |
| 11 | Documentation | Done | `README.md`, `notebooks/*.ipynb`, `reports/project_report.md`, `research_paper_draft.md`, `presentation_outline.md`, `viva_questions_answers.md` | Executed notebook & full academic deliverables |
| 12 | Vercel & GitHub | Done | `web/index.html`, `web/data/showcase_data.json`, `web/figures/` | Pushed to `https://github.com/harshkhamkar26/Sports-Analytics-Research` and deployed to `https://ipl-pressure-analytics-sports8.vercel.app` |
