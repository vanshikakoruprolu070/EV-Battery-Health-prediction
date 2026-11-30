# EV Battery Health Prediction Using Machine Learning

**Live demo:** https://ev-battery-health-prediction-x3ll.onrender.com

The demo runs on a free Render web service. It sleeps after 15 minutes without
traffic, so the first request can take about a minute. Prediction history is stored
in a local SQLite file and is cleared whenever the service restarts or redeploys.

Predicts the State of Health (SoH, in %) of a lithium-ion battery from summary
statistics of one full discharge cycle, and serves the model through a web dashboard.

## Dashboard
The Flask application has five sections:
- **Dashboard**: summary cards, battery-health ring, SoH over cycles, feature
  correlations, actual vs predicted SoH and recent predictions
- **Predict**: eight numeric inputs, a "Load sample row" button and a Battery Details panel
- **Analytics**: larger SoH, actual-vs-predicted, residual and correlation charts
- **History**: predictions saved in SQLite, with a clear button
- **About model**: features, dataset and limitations

Inputs far outside the training range are rejected, and nothing is saved for them.

## Dataset
Veeramsetty, V. and Keerthi Sri, G.V. (2026). *EV Lithium Ion Battery State of
Health Dataset*. Mendeley Data, version 2, DOI: 10.17632/7ctkcfnsdw.2.
https://data.mendeley.com/datasets/7ctkcfnsdw (licence: CC BY 4.0)

168 discharge cycles of one lithium-ion battery recorded at 24 C. According to the
dataset description, the data come from a NASA battery dataset (614 charge and
discharge cycles in total, of which 168 discharge cycles were used for SoH).

Model input: `data/processed/EV_Battery_Model_Dataset.csv`

## Method
1. Grouped 50,285 raw measurements into 168 cycle-level records (average, minimum and
   maximum voltage and current, measurement count, maximum time) and merged three files.
2. Removed duplicate columns, the constant temperature column and discharge capacity.
   SoH is discharge capacity divided by the original capacity, so keeping capacity
   would leak the target.
3. Compared Linear Regression, Ridge and Random Forest with a chronological split and
   with time-ordered cross-validation.
4. Final model: StandardScaler + Linear Regression on 8 features, fitted on the first
   80% of cycles and tested on the last 20%. The saved model is refitted on all 168 cycles.
5. Exploratory analysis in `notebooks/02_eda.ipynb` (figures in `reports/figures`).

## Results
| Model | Inputs | Validation | Result |
|---|---|---|---|
| A (used in the app) | 8 features, including average current and discharge time | Holdout, last 20% of cycles | MAE 0.09, R2 0.998 |
| B | 3 voltage features + cycle | Time-ordered cross-validation | mean MAE about 1.3, R2 about 0.80 |
| C | 3 voltage features only | Time-ordered cross-validation | R2 negative, MAE grows from about 1.5 to 8 |

Average current multiplied by discharge time reproduces the discharged capacity
(correlation with SoH 0.9999), so Model A works as a capacity estimator for full
constant-current discharges. Models B and C avoid that shortcut and are less accurate.

## Project structure
```
EV-Battery-Health-prediction/
├── app/
│   ├── app.py              Flask backend and API
│   ├── streamlit_app.py    optional Streamlit version
│   ├── static/             style.css, app.js
│   └── templates/          index.html, dashboard.html
├── data/
│   ├── raw/                original Excel files
│   └── processed/          EV_Battery_Model_Dataset.csv
├── database/               predictions.db (created automatically, not committed)
├── models/                 soh_model.joblib, features.json
├── notebooks/              01_data_preparation.ipynb, 02_eda.ipynb
├── reports/figures/        EDA figures
├── requirements.txt
└── README.md
```

## Run the app
```
pip install -r requirements.txt
python app/app.py
```
Then open http://127.0.0.1:5000

Python 3.10 was used. `scikit-learn==1.6.1` is pinned because the saved model was
trained with that version.

Optional Streamlit version:
```
python -m streamlit run app/streamlit_app.py
```

## Routes
| Route | Purpose |
|---|---|
| GET / | Dashboard page |
| POST /predict | Predict SoH from 8 numeric fields (returns `soh` or `error`) |
| GET /history | 20 newest saved predictions |
| GET /api/trend | SoH for all 168 recorded cycles |
| GET /api/sample | A random real row from the dataset |
| GET /api/analytics | Summary numbers, actual vs predicted, correlations |
| POST /api/clear | Delete all saved predictions |
| GET /dashboard | Redirects to the Analytics section |

## Deployment
Deployed as a Render web service from this GitHub repository.
- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn app.app:app`
- Python version: `python 3`

## Limitations
- One battery, one temperature (24 C), 168 cycles. Not validated on other batteries.
- Model A needs average current and discharge time from a full constant-current discharge.
- Voltage-only models fail when tested forward in time, because voltage flattens after
  about cycle 400 while SoH keeps falling.
- The logger's sampling interval changed from about 18.7 s to 9.4 s per sample between
  cycles 82 and 86, so Measurement_Count partly reflects the recording setup.
- The causes of the upward jumps in SoH are not established.
- Recorded data and manual entry only, with no live EV or Battery Management System connection.
- The history database is a local demo feature.