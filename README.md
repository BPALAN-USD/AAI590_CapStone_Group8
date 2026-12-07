# ChargeCast: EV Charging Demand Forecasting

AAI-590 Capstone, Group 8.

ChargeCast predicts EV charging demand from real workplace charging data. It answers two questions:

1. **Per session:** when a car plugs in, how much energy (kWh) will it take and how long (hours) will it stay?
2. **Per site:** at midnight, how much energy will each site deliver in each of the next 24 hours?

A Streamlit chat app lets you ask questions about the site forecasts in plain language, using a local language model.

## Data

- **ACN-Data** from Caltech: about 66,000 real charging sessions from three sites (`caltech`, `jpl`, `office001`), 2018 to September 2021. Pulling it needs an `ACN_API_TOKEN`.
- **Weather:** hourly temperature and rain from the Open-Meteo historical archive (no key needed).
- **Calendar:** US holidays, the Caltech winter break, and a COVID-period flag.
- **Synthetic sessions:** the notebook also generates ACN-style synthetic sessions, used to check the cleaning code and for calibration comparisons against the real data.

Everything is stored in a local DuckDB file, `dataset/chargecast.duckdb`. It is not committed. Rebuild it by running the notebook.

## Models and results

All numbers are test-set results on the `recent` split (test period May to Sep 2021). Lower error is better.

| Task | Baseline (driver history or last week) | Best model | Improvement |
|---|---|---|---|
| Session energy | 4.60 kWh MAE | XGBoost, 4.12 kWh | 10.5% |
| Session stay time | 2.25 h MAE | MLP, 1.81 h | 19.8% |
| Site demand, hourly | 8.08 kWh MAE (same hour last week) | LSTM, 6.54 kWh | 19% |
| Site demand, daily total | 82.5 kWh MAE (same hour last week) | LSTM, 92.3 kWh | worse |

- **Session models:** Ridge regression, XGBoost, and a multi-task PyTorch MLP that predicts energy and stay time together. The main benchmark is each driver's own past average.
- **Site demand:** a PyTorch LSTM that reads the past 168 hours and known calendar and weather information, and predicts all 24 hours at once.
- A second split, `precovid` (test Dec 2019 to Feb 2020), checks the models in a stable period. The full tables are in the notebook and in `results/`.

### Known limitations

- The LSTM under-predicts two sites in the recent test period. Average daily forecast against recorded: caltech 36 vs 193 kWh, office001 4.5 vs 24 kWh. JPL is close (353 vs 335 kWh).
- The LSTM relies on a scale correction fitted on validation data, because it is trained on log energy.
- The LSTM's daily totals are mixed against the weekly baseline: better on `precovid`, worse on `recent`.
- Only the LSTM is available to the app. XGBoost and the MLP were not saved to disk.

## Repository layout

| Path | Purpose |
|---|---|
| `ChargeCast_Full_Pipeline_1122.ipynb` | The full pipeline in one notebook: data acquisition, cleaning and EDA, features, session models, LSTM, results and conclusions |
| `ChargeCast_Full_Pipeline.ipynb` | Earlier version of the notebook |
| `src/chargecast/` | Reusable code: `db.py`, `cleaning.py`, `features.py`, `metrics.py`, `session_models.py`, `forecast.py` |
| `app.py` | Streamlit chat assistant |
| `models/` | Saved LSTM weights (`lstm_recent.pt`, `lstm_precovid.pt`) |
| `results/` | Test-set result tables as CSV |
| `figures/` | EDA and feature figures |
| `Capstone_Proposal_EV_Charging.md`, `Project_Plan_ChargeCast.*` | Proposal and project plan |

## Setup

Use Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run `ChargeCast_Full_Pipeline_1122.ipynb` from top to bottom. It works locally or in Colab. Set `ACN_API_TOKEN` in your environment (or Colab Secrets) to pull the real ACN-Data sessions.

## Run the assistant

The assistant uses a local model through [Ollama](https://ollama.com), so no data leaves your machine.

1. Run the notebook first so `dataset/chargecast.duckdb` exists.
2. Install and start Ollama, then download a model that supports tool calling:
   ```bash
   ollama pull llama3.1:8b
   ```
3. Start the app from the project folder:
   ```bash
   streamlit run app.py
   ```

To use a different model, set `OLLAMA_MODEL` before starting.

The app has a sidebar of quick questions. It calls the LSTM for dates inside the data range. For dates after the data ends (2021-09-13), it shows a clearly labeled average of past days of that weekday instead of a model forecast, because the model needs recent sessions and weather to run. The small local model can make mistakes on multi-step questions, so check its answers against the figures shown under each reply.

## Reproducibility

Models use a fixed random seed. Splits are chronological, never random, so no model sees the future. Validation data is used only for early stopping and tuning, and the test set is used once for final results.
