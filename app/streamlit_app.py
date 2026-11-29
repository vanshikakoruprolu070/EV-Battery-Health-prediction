import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score

BASE = Path(__file__).resolve().parent.parent
DB_PATH = BASE / "database" / "predictions.db"

st.set_page_config(page_title="EV Battery Health", layout="wide")


@st.cache_resource
def load_model():
    model = joblib.load(BASE / "models" / "soh_model.joblib")
    features = json.loads((BASE / "models" / "features.json").read_text())
    return model, features


@st.cache_data
def load_data():
    path = BASE / "data" / "processed" / "EV_Battery_Model_Dataset.csv"
    return pd.read_csv(path).sort_values("Cycle").reset_index(drop=True)


MODEL, FEATURES = load_model()
DATA = load_data()
RANGES = {f: (float(DATA[f].min()), float(DATA[f].max())) for f in FEATURES}


# ---------- database (same table as the Flask app) ----------
def get_db():
    DB_PATH.parent.mkdir(exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db():
    cols = ", ".join(f"{f} REAL NOT NULL" for f in FEATURES)
    with closing(get_db()) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS predictions ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "created_at TEXT NOT NULL, " + cols + ", "
            "predicted_soh REAL NOT NULL)"
        )
        conn.commit()


def save_prediction(values, soh):
    cols = ", ".join(FEATURES)
    marks = ", ".join("?" for _ in FEATURES)
    with closing(get_db()) as conn:
        conn.execute(
            f"INSERT INTO predictions (created_at, {cols}, predicted_soh) VALUES (?, {marks}, ?)",
            [datetime.now().strftime("%Y-%m-%d %H:%M:%S"), *values, soh],
        )
        conn.commit()


def load_history():
    with closing(get_db()) as conn:
        return pd.read_sql_query(
            "SELECT id, created_at, predicted_soh, " + ", ".join(FEATURES) +
            " FROM predictions ORDER BY id DESC LIMIT 50", conn)


def clear_history():
    with closing(get_db()) as conn:
        conn.execute("DELETE FROM predictions")
        conn.commit()


# ---------- helpers ----------
def status(soh):
    if soh >= 90:
        return "Excellent", "#1a9e5c"
    if soh >= 80:
        return "Good", "#1a9e5c"
    if soh >= 70:
        return "Fair", "#d99a00"
    return "Poor", "#d64545"


def check_inputs(values):
    for f, v in zip(FEATURES, values):
        lo, hi = RANGES[f]
        pad = 0.5 * (hi - lo)
        if not (lo - pad <= v <= hi + pad):
            return (f"{f.replace('_', ' ')} = {v:g} is outside the range the model was "
                    f"trained on ({lo:.6g} to {hi:.6g}). Please check the value.")
    return None


def gauge(soh):
    label, color = status(soh)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=soh, number={"suffix": "%"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
               "steps": [{"range": [0, 70], "color": "#f8d7d7"},
                         {"range": [70, 80], "color": "#fdf0c8"},
                         {"range": [80, 100], "color": "#d6f0e0"}]}))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=30, b=10))
    return fig, label


@st.cache_data
def holdout_results():
    split = int(len(DATA) * 0.8)
    m = clone(MODEL).fit(DATA.iloc[:split][FEATURES], DATA["SoH"].iloc[:split])
    test = DATA.iloc[split:]
    pred_test = m.predict(test[FEATURES])
    return {
        "split_cycle": int(test["Cycle"].iloc[0]),
        "mae": float(mean_absolute_error(test["SoH"], pred_test)),
        "r2": float(r2_score(test["SoH"], pred_test)),
        "pred_all": m.predict(DATA[FEATURES]),
    }


def load_sample():
    row = DATA.sample(1).iloc[0]
    for f in FEATURES:
        st.session_state[f] = float(row[f])
    st.session_state["sample_note"] = (
        f"Loaded a real row from the dataset (cycle {int(row['Cycle'])}, "
        f"actual SoH {row['SoH']:.2f}%).")


# ---------- pages ----------
def page_predict():
    st.title("Predict battery SoH")
    st.caption("Enter the measurements from one full discharge cycle.")
    for f in FEATURES:
        st.session_state.setdefault(f, float(DATA[f].median()))

    left, right = st.columns([3, 2])
    with left:
        st.button("Load sample row", on_click=load_sample)
        if "sample_note" in st.session_state:
            st.caption(st.session_state["sample_note"])
        c1, c2 = st.columns(2)
        for i, f in enumerate(FEATURES):
            lo, hi = RANGES[f]
            with (c1 if i % 2 == 0 else c2):
                st.number_input(f.replace("_", " "), key=f, format="%.6f",
                                step=max((hi - lo) / 100, 1e-6),
                                help=f"Training range: {lo:.6g} to {hi:.6g}")
        run = st.button("Predict SoH", type="primary")

    if run:
        values = [float(st.session_state[f]) for f in FEATURES]
        problem = check_inputs(values)
        if problem:
            st.session_state.pop("last_soh", None)
            left.error(problem)
        else:
            soh = round(float(MODEL.predict(pd.DataFrame([values], columns=FEATURES))[0]), 2)
            save_prediction(values, soh)
            st.session_state["last_soh"] = soh

    with right:
        if "last_soh" in st.session_state:
            fig, label = gauge(st.session_state["last_soh"])
            st.plotly_chart(fig)
            st.subheader(label)
            st.caption("Excellent 90+ | Good 80-90 | Fair 70-80 | Poor below 70")
        else:
            st.info("The predicted SoH will appear here.")


def page_analytics():
    st.title("Battery analytics")
    res = holdout_results()
    cols = st.columns(5)
    cols[0].metric("Discharge cycles", len(DATA))
    cols[1].metric("SoH range", f"{DATA['SoH'].min():.1f} to {DATA['SoH'].max():.1f}")
    cols[2].metric("Cycles below 80%", int((DATA["SoH"] < 80).sum()))
    cols[3].metric("Holdout MAE", f"{res['mae']:.3f}")
    cols[4].metric("Holdout R2", f"{res['r2']:.3f}")

    st.subheader("SoH degradation over cycles")
    fig = go.Figure()
    fig.add_scatter(x=DATA["Cycle"], y=DATA["SoH"], mode="lines", name="SoH")
    fig.add_hline(y=80, line_dash="dash", line_color="orange", annotation_text="80% line")
    fig.update_layout(xaxis_title="Cycle", yaxis_title="SoH (%)", height=350)
    st.plotly_chart(fig)

    st.subheader("Actual vs predicted SoH")
    fig = go.Figure()
    fig.add_scatter(x=DATA["Cycle"], y=DATA["SoH"], mode="lines", name="Actual")
    fig.add_scatter(x=DATA["Cycle"], y=res["pred_all"], mode="lines", name="Predicted",
                    line=dict(dash="dash"))
    fig.add_vrect(x0=res["split_cycle"], x1=int(DATA["Cycle"].max()),
                  fillcolor="royalblue", opacity=0.1, line_width=0)
    fig.update_layout(xaxis_title="Cycle", yaxis_title="SoH (%)", height=350)
    st.plotly_chart(fig)
    st.caption("This predicted line comes from a copy of the model fitted on the first 80% of "
               "cycles. Left of the shaded area it is in-sample; the shaded area (last 20%) "
               "is a true holdout, and the cards above are computed from it.")

    st.subheader("Correlation of each feature with SoH")
    corr = DATA[FEATURES].corrwith(DATA["SoH"]).sort_values()
    fig = go.Figure(go.Bar(x=corr.values, y=[c.replace("_", " ") for c in corr.index],
                           orientation="h"))
    fig.update_layout(height=350, xaxis_title="Correlation")
    st.plotly_chart(fig)


def page_history():
    st.title("Prediction history")
    hist = load_history()
    if hist.empty:
        st.info("No predictions saved yet.")
        return
    st.dataframe(hist, hide_index=True)
    st.line_chart(hist.sort_values("id").set_index("id")["predicted_soh"])
    if st.button("Clear history"):
        clear_history()
        st.rerun()


init_db()
tab_predict, tab_analytics, tab_history = st.tabs(["Predict", "Analytics", "History"])
with tab_predict:
    page_predict()
with tab_analytics:
    page_analytics()
with tab_history:
    page_history()