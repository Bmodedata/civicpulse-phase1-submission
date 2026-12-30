# Design Update v2 — CivicPulse Phase 2: Forecasting & Resolution-Time Models

**Project:** CivicPulse Phase 2 — Vidarbha Urja Vitaran Limited (VUVL), Nagpur Region  
**Team:** Team No 1 (Swetha R, Anubha Chaturvedi, Adebola Bakare, Folorunso Habeebullahi Taye)  
**Mentor:** Chandan Mishra  
**Date:** December 30, 2026 | **Due:** December 31, 2026 (Month 2, Week 1)  
**Reference Repository:** https://github.com/Bmodedata/civicpulse-phase1  
**Live Phase 1 Dashboard:** https://civicpulse-phase1-bcj2d5g8qkq58asaw3pk2j.streamlit.app/

## Volume Forecast

We will build a daily complaint-volume forecasting model with a **14-day forward horizon** at the subdivision level (covering all 14 mapped VUVL subdivisions in Nagpur, excluding `Unallocated` rows) to help field teams plan crew and transformer capacity two weeks ahead.

- **Data source:** Validated Phase 1 warehouse (`data/warehouse/clean_dockets.parquet`, Nov 2025 – Oct 2026; `30,475` clean rows / `29,240` mapped dockets across 14 subdivisions, with `1,235` `Unallocated` rows excluded).
- **Target & granularity:** Daily docket counts logged per subdivision (`logged_ts`, IST-converted), capturing seasonal spikes such as the July 2026 monsoon peak (`>4,500` complaints/month).
- **Candidate models:** Seasonal naive baseline compared against **LightGBM** and **scikit-learn** regressors using lagged daily counts, 7/14/28-day rolling averages, day-of-week, and month/seasonality features.
- **Validation & tracking:** Time-based rolling backtest (no random train/test splits, strict temporal leakage prevention), evaluated with **MAE** and **RMSE**, with parameters and runs logged in **MLflow**.

## Resolution-Time Model

We will build a docket-level restoration-time prediction model estimating expected hours to closure (`closed_ts - logged_ts`) and optionally flagging high-risk SLA-breach candidates at complaint intake.

- **Data source & target:** Valid closed dockets only (`26,775` mapped closed rows with `closed_ts >= logged_ts`), reporting both median/P90 context and sensitivity against Phase 1 `CL-001` shift-end batch-closure cohorts (`00:00`, `08:00`, `16:00` IST).
- **Intake-only features (no leakage):** `SUBDIVISION`, `NATURE`, `CONS_CAT`, `FEEDER`, `MODE`, hour of day, day of week, and trailing recent open backlog—strictly excluding any post-closure timestamps or outcome fields.
- **Candidate models:** Median/quantile baseline compared against a **LightGBM** regressor for hours-to-close (and an optional SLA-breach binary classifier evaluated with **Precision**, **Recall**, and **F1 score**).
- **Evaluation & serving:** Regression evaluated on **MAE**, **RMSE**, and **P90 error**, tracked in **MLflow**. Planned delivery via batch scoring or a lightweight **FastAPI** service, with **Prefect**, **Docker**, and **GitHub Actions** integration targeted for Week 4.

## Out of Scope

- **Unapproved weather features:** External rainfall, wind-speed, temperature, lightning, or forecast weather APIs are strictly **out of scope** unless VUVL formally agrees to the data source and usage.
- **Unconfirmed storm-day exclusions:** The four official declared storm dates and affected subdivisions requested from VUVL in Phase 1 remain pending client confirmation and are excluded from automated rules until signed off.
- **Personal consumer data (PII):** `CONSUMER_NAME` and `CONTACT` fields remain dropped at ingestion and will never be stored or used as model features.
- **Real-time streaming & automated dispatch:** Phase 2 covers batch forecasting and intake risk scoring—not live SCADA integration, real-time streaming pipelines, or automated crew routing.
- **Unallocated & non-restoration records:** `TEST`, billing, new-connection, and `Unallocated` subdivision rows (`1,235` dockets) are excluded from model training and scoring.

## Approval Record (Team Log)

| Role | Name | Status | Approval Date / Notes |
| :--- | :--- | :--- | :--- |
| Author | Swetha R | Submitted for review | Dec 30, 2026 |
| Mentor | Chandan Mishra | Pending approval (Day 3 gate) | [Add date & note after sign-off] |
| Client | Prakash Deshmukh (VUVL) | Pending confirmation (weather / storm dates) | [Add date if applicable] |# Design Update v2 — CivicPulse Phase 2: Forecasting & Resolution-Time Models
