# AAI-590 Capstone Proposal — Group 8

## ChargeCast: GenAI-Assisted EV Charging Demand Forecasting

---

## 1. Problem Statement

EV adoption is growing faster than charging infrastructure. Two linked pain points follow:

1. **Drivers and operators:** chargers get congested, sessions run long, and idle "plug hogging" blocks other drivers. Nobody knows ahead of time how much energy a session will draw or how long it will occupy a port.
2. **Planners and utilities:** programs such as the federal NEVI (National Electric Vehicle Infrastructure) program fund new charger buildout. Planners need data-driven forecasts of how many sessions a site will see, and when, to size equipment and anticipate grid load.

This project addresses both levels with one system:

- **Session level (E3):** predict the **energy delivered (kWh)** and **session duration (minutes)** of an individual charging session at plug-in time.
- **Site level (E4):** forecast **sessions per hour** and **aggregate kWh per hour** at each charging site.
- **GenAI layer:** an LLM assistant turns the model outputs into (a) recommendations to drivers on when to charge and (b) site-planning summaries for operators and planners.

## 2. Research Questions / Hypotheses

- **RQ1:** Can session energy and duration be predicted at plug-in time from temporal, user-history, and site features better than a historical-mean baseline? *Hypothesis:* gradient boosting cuts MAE by ≥20% vs. the per-user mean baseline.
- **RQ2:** Do deep sequence models (LSTM / Temporal Fusion Transformer) beat classical time-series baselines (seasonal naive, SARIMA, XGBoost with lag features) for hourly site demand?
- **RQ3:** Do session-level predictions, aggregated, improve site-level forecasts (bottom-up vs. top-down)?
- **RQ4 (GenAI):** Can an LLM grounded in model outputs produce recommendations that are accurate (consistent with the forecasts) and useful (rated by human evaluators)?

## 3. Datasets

| Dataset | Source | Content | Role |
|---|---|---|---|
| **Caltech ACN-Data** | ev.caltech.edu (free API token) | Session-level records from Caltech, JPL, and office sites: connect/disconnect/done-charging times, kWh delivered, user ID, and user inputs (requested kWh, departure time) for a subset | **Primary**: E3 and E4 |
| **City of Palo Alto EV Charging** | Palo Alto open data portal | Public station sessions: start/end time, energy, station, address | Generalization test (public chargers) |
| **City of Boulder EV Charging** | Boulder open data portal | Public station sessions: start time, duration, energy | Second generalization test |
| **NREL AFDC Station Locator** | developer.nrel.gov (free API key) | Station location, charger level, port count, network | Site features and buildout context |
| **NOAA weather** (optional) | NOAA / Meteostat | Hourly temperature and precipitation | Exogenous features |
| **US federal holidays / academic calendar** | Public | Calendar features | Exogenous features |

**Planned checks in Module 3:** time-zone normalization, sessions with 0 kWh or negative duration, outlier durations (multi-day), duplicate sessions, missing user inputs, COVID-era behavior shift (2020–2021), and schema differences across the three sources. We'll confirm each dataset's terms of use and license before submission.

## 4. Targets and Problem Formulation

| Task | Unit of prediction | Target(s) | Type |
|---|---|---|---|
| **E3: Session prediction** | One session at plug-in | `kWh_delivered`, `session_duration_min` (also `charging_duration_min` vs. idle time) | Tabular regression, multi-output |
| **E4: Site demand forecasting** | Site × hour | `sessions_per_hour`, `kWh_per_hour` | Multi-horizon time-series regression (24h and 168h ahead) |

**Features (E3):** hour, day of week, month, holiday flag, site, station type, user history (rolling mean kWh/duration, visit count), user-entered requested kWh and departure time (when present), weather, and site occupancy at plug-in.
**Features (E4):** lagged demand (1h, 24h, 168h), rolling statistics, calendar, weather, port count, and aggregated E3 predictions (for RQ3).

**Splits:** chronological train / validation / test (no random shuffling) to avoid leakage. We'll also hold out sites to test generalization (train on ACN, test on Palo Alto/Boulder).

## 5. Methods

### Course method requirements
- **Traditional ML:** linear regression, seasonal naive, and XGBoost serve as baselines and comparison models.
- **Required neural network:** an **LSTM** (RNN) for hourly site demand, plus an **MLP** (feed-forward network) for session kWh and duration.
- **Model training:** both networks are built and **trained from scratch in PyTorch** on our own ACN-Data features. Nothing is copied from a tutorial; the problem framing, pipeline, and model comparison are our own work.
- **Compute:** the models are small enough to train on a laptop CPU or a free Colab GPU. The TFT is a stretch goal only.
- **Instructor check-in:** a Zoom review of the chosen methods is scheduled for Nov 20.

### Baselines
- E3: global mean, per-user historical mean, linear regression.
- E4: seasonal naive (same hour last week), SARIMA/Prophet.

### Proposed models (trained from scratch, Module 5)
- **E3:** XGBoost/LightGBM, and a feed-forward neural network (PyTorch) with entity embeddings for user and site. The network will have quantile heads to give prediction intervals.
- **E4:** a multi-site **LSTM** sequence-to-sequence model, plus a **Temporal Fusion Transformer** (built in PyTorch Forecasting, trained from scratch on our data). XGBoost with lag features serves as a strong non-deep benchmark.

### Optimization (Module 6)
- Hyperparameter search with Optuna, using time-series cross-validation (rolling origin).
- Feature ablation and SHAP for interpretability.
- Error analysis by site, hour, and user segment.

### GenAI layer
- **Driver assistant:** given a driver's plug-in context, the predicted kWh/duration, and the site forecast, the LLM recommends when and where to charge, e.g. "Site X is forecast at 90% occupancy 9–11 AM; arriving after 1 PM saves ~40 min."
- **Planner assistant:** produces a site-planning summary from the E4 forecasts (peak hours, utilization, projected kWh, whether ports should be added).
- **Grounding:** a tool-calling or RAG pattern. The LLM may only use numbers returned by our models, which reduces hallucination.
- **Candidate LLMs:** an open-weight model (e.g., Llama or Mistral family) vs. a hosted API (e.g., Snowflake Cortex). We'll compare cost, latency, and licensing.

## 6. Evaluation

| Component | Metrics |
|---|---|
| E3 regression | MAE, RMSE, R², MAPE (on sessions > 1 kWh); quantile coverage of 80% intervals |
| E4 forecasting | MAE, RMSE, sMAPE, MASE vs. seasonal naive, by horizon (1h, 24h, 168h) |
| Generalization | Same metrics on held-out Palo Alto / Boulder sites |
| GenAI | Factual consistency (% of recommendation numbers matching model outputs), and a 1–5 human usefulness rating on a sample of ~50 outputs |

**Success criteria:** E3 beats the per-user mean baseline by ≥20% MAE. E4 has MASE < 1 at the 24h horizon. GenAI outputs are ≥95% factually consistent.

## 7. System Architecture

```
 Raw data (ACN API, Palo Alto, Boulder, NREL, NOAA)
            │
            ▼
 Ingestion & cleaning (Python / DuckDB)     ──►  Feature store (DuckDB / Parquet: session + site-hour tables)
            │
     ┌──────┴────────┐
     ▼               ▼
 E3 Session model   E4 Site forecaster (LSTM / TFT)
 (XGBoost / NN)          │
     └──────┬────────────┘
            ▼
   Prediction API (FastAPI)
            │
            ▼
   LLM assistant (tool calling) ──► Streamlit app: Driver view | Planner view
```

## 8. Project Plan (Agile, 1-week sprints)

| Week | Sprint goal | Deliverables |
|---|---|---|
| 1 | Proposal & data access | This proposal; API keys; raw data pulled |
| 2 | Project management setup | Jira/Trello backlog, roles, repo, code-review process |
| 3 | Data cleaning & EDA | Cleaning pipeline, EDA notebook, data-quality report |
| 4 | Literature review & method selection | Summary of prior ACN/EV forecasting work; final model choice |
| 5 | Model training | Baselines + XGBoost/NN (E3), LSTM/TFT (E4) |
| 6 | Evaluation & tuning | Optuna tuning, SHAP, generalization tests |
| 7 | GenAI integration, app & final report | Streamlit demo, final report, presentation, licensing discussion |

### Team Roles (to be assigned)
- **Data engineer:** ingestion, cleaning, feature tables.
- **ML engineer (session):** E3 models and evaluation.
- **ML engineer (forecasting):** E4 models and evaluation.
- **GenAI / app lead:** LLM assistant, Streamlit app, deployment.
- *(Shared: report writing, code reviews, presentation.)*

## 9. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| ACN user inputs are sparse | Build models both with and without user inputs; report each |
| Distribution shift (COVID, site changes) | Chronological splits; train on post-2021 data; add regime indicator |
| Sparse hourly counts at small sites | Aggregate to site groups; use Poisson/Tweedie loss |
| TFT training cost | Small model; Colab/GPU; XGBoost fallback |
| LLM hallucination | Tool-grounded outputs, consistency check, temperature 0 |
| Data licensing | Verify each source's terms; cite all sources |

## 10. Productionization and Licensing Considerations (Module 7)

- **Model licenses:** XGBoost (Apache-2.0), PyTorch (BSD), and PyTorch Forecasting (MIT) allow commercial use. Open-weight LLMs vary (e.g., Llama community license restrictions vs. Apache-2.0 Mistral models). Hosted APIs bring their own terms of service and data-privacy rules.
- **Data licenses:** follow ACN-Data's terms of use and the open data licenses of Palo Alto and Boulder.
- **Deployment concerns:** monitoring for data drift as new EV models and user behavior change, scheduled retraining, inference latency, and protecting the privacy of user-level charging histories.

## 11. Expected Contributions

1. A combined session-level and site-level EV charging demand model, evaluated across private (workplace/campus) and public charging contexts.
2. An empirical comparison of classical, gradient-boosting, and deep time-series models on hourly charging demand.
3. A grounded GenAI assistant that turns forecasts into actions for drivers and planners.

## References (to be expanded in Module 4)

- Lee, Z. J., Li, T., & Low, S. H. (2019). *ACN-Data: Analysis and Applications of an Open EV Charging Dataset.* Proceedings of ACM e-Energy '19.
- Lim, B., Arık, S. Ö., Loeff, N., & Pfister, T. (2021). *Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting.* International Journal of Forecasting.
- Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* KDD.
- U.S. DOT / Joint Office of Energy and Transportation: NEVI Formula Program guidance.
