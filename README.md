# EV Battery Health Prediction Using Machine Learning

Predicts the State of Health (SoH) of a lithium-ion battery from the
measurements of one full discharge cycle.

## Dataset
EV Lithium Ion Battery SoH Dataset (Mendeley Data): 168 labelled cycles,
ambient temperature 24 C, single battery.
Source: Veeramsetty, V., "EV Lithium Ion Battery State of Health Dataset",
Mendeley Data. https://data.mendeley.com/datasets/7ctkcfnsdw

Model input: `data/processed/EV_Battery_Model_Dataset.csv`

## Method
1. Aggregated 50,285 raw measurements into 168 cycle-level records and
   merged three files.
2. Removed duplicate columns, the constant temperature column and
   discharge capacity (SoH is capacity divided by initial capacity, so
   it would leak the target).
3. Validated with time-ordered cross-validation.
4. Final model: Linear Regression with StandardScaler on 8 features.
   Holdout MAE 0.09, R2 0.998.

## Project structure
- `data/raw`: original Excel files
- `data/processed`: cleaned dataset
- `notebooks`: data preparation, modelling and EDA
- `models`: saved model and feature list
- `app`: Flask dashboard with SQLite prediction history

## Run the app
    pip install -r requirements.txt
    python app/app.py
Then open http://127.0.0.1:5000

## Limitations
- One battery, one temperature (24 C), 168 cycles.
- The model depends on discharge duration, so it works as a capacity
  estimator on full constant-current discharges.
- Inputs outside the training range give unreliable results, so the
  app rejects them.
- Recorded data only, with no live EV or BMS connection.
- The logger's sampling interval changed from about 18.7 s to 9.4 s per
  sample between cycles 82 and 86, so Measurement_Count partly reflects
  the recording setup and is not a pure battery measurement.