import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify,redirect, render_template, request
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score

BASE = Path(__file__).resolve().parent.parent
DB_PATH = BASE / "database" / "predictions.db"
model = joblib.load(BASE / "models" / "soh_model.joblib")
FEATURES = json.loads((BASE / "models" / "features.json").read_text())

DATA = (
    pd.read_csv(BASE / "data" / "processed" / "EV_Battery_Model_Dataset.csv")
    .sort_values("Cycle")
    .reset_index(drop=True)
)
RANGES = {f: (float(DATA[f].min()), float(DATA[f].max())) for f in FEATURES}

app = Flask(__name__)


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    DB_PATH.parent.mkdir(exist_ok=True)
    feature_cols = ", ".join(f"{f} REAL NOT NULL" for f in FEATURES)
    with closing(get_db()) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS predictions ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "created_at TEXT NOT NULL, "
            f"{feature_cols}, "
            "predicted_soh REAL NOT NULL)"
        )
        conn.commit()


init_db()


@app.route("/")
def home():
    config = {"features": FEATURES, "ranges": RANGES}
    return render_template("index.html", config=config)

@app.route("/dashboard")
def dashboard():
    return redirect("/#analytics")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    try:
        values = [float(data[f]) for f in FEATURES]
    except (KeyError, ValueError, TypeError):
        return jsonify(error="Please fill in every field with a number."), 400

    for f, v in zip(FEATURES, values):
        lo, hi = RANGES[f]
        pad = 0.5 * (hi - lo)
        if not (lo - pad <= v <= hi + pad):
            return jsonify(
                error=f"{f.replace('_', ' ')} = {v:g} is outside the range the model "
                      f"was trained on ({lo:.6g} to {hi:.6g}). Please check the value."
            ), 400

    X = pd.DataFrame([values], columns=FEATURES)
    soh = round(float(model.predict(X)[0]), 2)

    cols = ", ".join(FEATURES)
    marks = ", ".join("?" for _ in FEATURES)
    with closing(get_db()) as conn:
        conn.execute(
            f"INSERT INTO predictions (created_at, {cols}, predicted_soh) "
            f"VALUES (?, {marks}, ?)",
            [datetime.now().strftime("%Y-%m-%d %H:%M:%S"), *values, soh],
        )
        conn.commit()

    return jsonify(soh=soh)


@app.route("/history")
def history():
    with closing(get_db()) as conn:
        rows = conn.execute(
            "SELECT id, created_at, predicted_soh, Maximum_Time, Average_Voltage "
            "FROM predictions ORDER BY id DESC LIMIT 20"
        ).fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/api/trend")
def trend():
    return jsonify(cycle=DATA["Cycle"].tolist(), soh=DATA["SoH"].tolist())


@app.route("/api/sample")
def sample():
    row = DATA.sample(1).iloc[0]
    return jsonify(
        cycle=int(row["Cycle"]),
        soh=float(row["SoH"]),
        values={f: float(row[f]) for f in FEATURES},
    )


@app.route("/api/clear", methods=["POST"])
def clear():
    with closing(get_db()) as conn:
        conn.execute("DELETE FROM predictions")
        conn.commit()
    return jsonify(ok=True)


_split = int(len(DATA) * 0.8)
_train = DATA.iloc[:_split]
_test = DATA.iloc[_split:]
_m_holdout = clone(model).fit(_train[FEATURES], _train["SoH"])
_pred_test = _m_holdout.predict(_test[FEATURES])
_mae = float(mean_absolute_error(_test["SoH"], _pred_test))
_r2 = float(r2_score(_test["SoH"], _pred_test))
_split_cycle = int(_test["Cycle"].iloc[0])
_pred_insample = [round(float(v), 2) for v in model.predict(DATA[FEATURES])]
_corr = {f: round(float(DATA[f].corr(DATA["SoH"])), 4) for f in FEATURES}


@app.route("/api/analytics")
def analytics():
    with closing(get_db()) as conn:
        count = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]

    stats = {
        "cycles": len(DATA),
        "soh_min": round(float(DATA["SoH"].min()), 2),
        "soh_max": round(float(DATA["SoH"].max()), 2),
        "below80": int((DATA["SoH"] < 80).sum()),
        "mae": round(_mae, 4),
        "r2": round(_r2, 4),
        "split_cycle": _split_cycle,
        "predictions_made": int(count),
    }
    return jsonify(
        stats=stats,
        cycle=DATA["Cycle"].tolist(),
        actual=[round(float(v), 2) for v in DATA["SoH"].tolist()],
        predicted=_pred_insample,
        corr=_corr,
    )

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)