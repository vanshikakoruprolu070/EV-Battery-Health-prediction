import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score


def get_base_dir():
    # Resolve the project root directory relative to this script.
    return Path(__file__).resolve().parent.parent


def get_db_path():
    # Return the file path to the SQLite predictions database.
    return get_base_dir() / "database" / "predictions.db"


def get_db_connection():
    # Create and return a connection to the SQLite database.
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(db_path)


def init_db(features):
    # Initialize the SQLite predictions table if it does not already exist.
    cols = ", ".join(f"{f} REAL NOT NULL" for f in features)
    with closing(get_db_connection()) as conn:
        conn.execute(
            f"CREATE TABLE IF NOT EXISTS predictions ("
            f"id INTEGER PRIMARY KEY AUTOINCREMENT, "
            f"created_at TEXT NOT NULL, {cols}, "
            f"predicted_soh REAL NOT NULL)"
        )
        conn.commit()


def save_prediction(features, values, soh):
    # Insert a new prediction record and its input features into SQLite.
    cols = ", ".join(features)
    placeholders = ", ".join("?" for _ in features)
    with closing(get_db_connection()) as conn:
        conn.execute(
            f"INSERT INTO predictions (created_at, {cols}, predicted_soh) VALUES (?, {placeholders}, ?)",
            [datetime.now().strftime("%Y-%m-%d %H:%M:%S"), *values, soh],
        )
        conn.commit()


def load_history(features):
    # Fetch all saved prediction records from SQLite ordered by descending ID.
    cols = ", ".join(features)
    with closing(get_db_connection()) as conn:
        return pd.read_sql_query(
            f"SELECT id, created_at, predicted_soh, {cols} FROM predictions ORDER BY id DESC",
            conn,
        )


def clear_history():
    # Delete all records from the predictions table in the SQLite database.
    with closing(get_db_connection()) as conn:
        conn.execute("DELETE FROM predictions")
        conn.commit()


@st.cache_resource
def load_model_and_features():
    # Load the trained scikit-learn pipeline and feature schema with resource caching.
    base = get_base_dir()
    model = joblib.load(base / "models" / "soh_model.joblib")
    features = json.loads((base / "models" / "features.json").read_text(encoding="utf-8"))
    return model, features


@st.cache_data
def load_dataset():
    # Load and sort the processed EV battery discharge dataset with data caching.
    path = get_base_dir() / "data" / "processed" / "EV_Battery_Model_Dataset.csv"
    return pd.read_csv(path).sort_values("Cycle").reset_index(drop=True)


def compute_feature_ranges(data, features):
    # Compute the minimum, maximum, and valid 50% padded bounds for each feature.
    ranges = {}
    for f in features:
        lo = float(data[f].min())
        hi = float(data[f].max())
        pad = 0.5 * (hi - lo)
        ranges[f] = {
            "min": lo,
            "max": hi,
            "pad": pad,
            "pad_min": lo - pad,
            "pad_max": hi + pad,
        }
    return ranges


@st.cache_data
def evaluate_models(data, features, _model):
    # Train an 80/20 holdout clone and compute both in-sample and out-of-sample metrics.
    split_idx = int(len(data) * 0.8)
    train_df = data.iloc[:split_idx]
    test_df = data.iloc[split_idx:]

    pred_insample = _model.predict(data[features])
    mae_insample = float(mean_absolute_error(data["SoH"], pred_insample))
    r2_insample = float(r2_score(data["SoH"], pred_insample))

    clone_model = clone(_model).fit(train_df[features], train_df["SoH"])
    pred_test = clone_model.predict(test_df[features])
    mae_holdout = float(mean_absolute_error(test_df["SoH"], pred_test))
    r2_holdout = float(r2_score(test_df["SoH"], pred_test))
    pred_holdout_all = clone_model.predict(data[features])

    return {
        "split_idx": split_idx,
        "split_cycle": int(test_df["Cycle"].iloc[0]),
        "mae_insample": mae_insample,
        "r2_insample": r2_insample,
        "pred_insample": pred_insample,
        "mae_holdout": mae_holdout,
        "r2_holdout": r2_holdout,
        "pred_test": pred_test,
        "pred_holdout_all": pred_holdout_all,
        "test_cycles": test_df["Cycle"].values,
    }


def validate_feature_inputs(values, features, ranges):
    # Check if user inputs lie within 50% padding of the training minimum and maximum.
    for f, v in zip(features, values):
        r = ranges[f]
        if not (r["pad_min"] <= v <= r["pad_max"]):
            name = f.replace("_", " ")
            return (
                f"Input value for '{name}' ({v:.5g}) is outside the acceptable range. "
                f"Training range is [{r['min']:.5g}, {r['max']:.5g}], allowing ±50% padding "
                f"[{r['pad_min']:.5g}, {r['pad_max']:.5g}]. Please adjust your input."
            )
    return None


def get_soh_status(soh):
    # Return the categorical health tier and color indicator for a given SoH percentage.
    if soh >= 90:
        return "Excellent", "#10b981", "#ecfdf5"
    elif soh >= 80:
        return "Good", "#2563eb", "#eff6ff"
    elif soh >= 70:
        return "Fair", "#f59e0b", "#fffbeb"
    else:
        return "Poor", "#ef4444", "#fef2f2"


def build_soh_gauge(soh):
    # Build a responsive Plotly gauge indicator illustrating the battery health classification.
    label, bar_color, _ = get_soh_status(soh)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=soh,
            number={"suffix": "%", "font": {"size": 36, "color": "#0f172a", "family": "Inter, sans-serif"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94a3b8", "tickfont": {"size": 11}},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#f1f5f9",
                "borderwidth": 1,
                "bordercolor": "#cbd5e1",
                "steps": [
                    {"range": [0, 70], "color": "#fee2e2"},
                    {"range": [70, 80], "color": "#fef3c7"},
                    {"range": [80, 90], "color": "#dbeafe"},
                    {"range": [90, 100], "color": "#d1fae5"},
                ],
                "threshold": {
                    "line": {"color": "#dc2626", "width": 3},
                    "thickness": 0.8,
                    "value": 80.0,
                },
            },
        )
    )
    fig.update_layout(
        height=270,
        margin=dict(l=25, r=25, t=25, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#0f172a", family="Inter, system-ui, sans-serif"),
    )
    return fig, label, bar_color


def build_soh_cycle_chart(data, cycle_min, cycle_max):
    # Generate the interactive Plotly line chart of SoH vs cycle with threshold and annotations.
    filtered = data[(data["Cycle"] >= cycle_min) & (data["Cycle"] <= cycle_max)]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=filtered["Cycle"],
            y=filtered["SoH"],
            mode="lines+markers",
            name="Measured SoH",
            line=dict(color="#2563eb", width=2.5),
            marker=dict(size=5, color="#1d4ed8", symbol="circle"),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.05)",
            hovertemplate="<b>Discharge Cycle %{x}</b><br>State of Health: <b>%{y:.2f}%</b><extra></extra>",
        )
    )
    fig.add_hline(
        y=80,
        line_dash="dash",
        line_color="#dc2626",
        line_width=2,
        annotation_text="80% End-of-Life (EOL) Threshold",
        annotation_position="bottom right",
        annotation_font=dict(color="#dc2626", size=11),
    )

    if cycle_min <= 84 <= cycle_max:
        fig.add_vline(
            x=84,
            line_dash="dot",
            line_color="#64748b",
            line_width=2,
            annotation_text="Sampling Change (18.7s → 9.4s)",
            annotation_position="top left",
            annotation_font=dict(color="#475569", size=10),
        )

    if cycle_min <= 313 <= cycle_max and 313 in filtered["Cycle"].values:
        row_313 = filtered[filtered["Cycle"] == 313].iloc[0]
        fig.add_annotation(
            x=313,
            y=row_313["SoH"],
            text="Jump (+7.4%)",
            showarrow=True,
            arrowhead=2,
            arrowcolor="#0f172a",
            arrowsize=1,
            arrowwidth=1.5,
            ax=0,
            ay=-40,
            bgcolor="#ffffff",
            bordercolor="#94a3b8",
            borderwidth=1,
            font=dict(color="#0f172a", size=11, family="Inter, sans-serif"),
        )

    fig.update_layout(
        height=390,
        margin=dict(l=45, r=25, t=30, b=45),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        xaxis=dict(title="Discharge Cycle Number", gridcolor="#f1f5f9", zeroline=False, linecolor="#cbd5e1"),
        yaxis=dict(title="State of Health (%)", gridcolor="#f1f5f9", zeroline=False, linecolor="#cbd5e1"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_feature_cycle_chart(data, feature_name):
    # Create a Plotly line chart depicting feature trajectory across battery cycles.
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data["Cycle"],
            y=data[feature_name],
            mode="lines+markers",
            name=feature_name.replace("_", " "),
            line=dict(color="#0284c7", width=2),
            marker=dict(size=4),
            fill="tozeroy",
            fillcolor="rgba(2, 132, 199, 0.04)",
            hovertemplate="<b>Cycle %{x}</b><br>Value: %{y:.5g}<extra></extra>",
        )
    )
    fig.add_vline(
        x=84,
        line_dash="dot",
        line_color="#64748b",
        line_width=1.5,
        annotation_text="Sampling Change (cycles 82–86)",
        annotation_position="top left",
        annotation_font=dict(color="#475569", size=10),
    )
    fig.update_layout(
        height=340,
        margin=dict(l=45, r=25, t=30, b=45),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        xaxis=dict(title="Discharge Cycle", gridcolor="#f1f5f9", linecolor="#cbd5e1"),
        yaxis=dict(title=feature_name.replace("_", " "), gridcolor="#f1f5f9", linecolor="#cbd5e1"),
    )
    return fig


def build_feature_soh_scatter(data, feature_name):
    # Render a scatter plot of SoH versus selected feature colored by cycle sequence.
    fig = px.scatter(
        data,
        x=feature_name,
        y="SoH",
        color="Cycle",
        color_continuous_scale="Plasma",
        hover_data={"Cycle": True, "SoH": ":.2f", feature_name: ":.5g"},
        labels={
            feature_name: feature_name.replace("_", " "),
            "SoH": "State of Health (%)",
            "Cycle": "Cycle",
        },
    )
    fig.update_traces(marker=dict(size=8, opacity=0.85, line=dict(width=0.75, color="#ffffff")))
    fig.update_layout(
        height=340,
        margin=dict(l=45, r=25, t=30, b=45),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        xaxis=dict(gridcolor="#f1f5f9", linecolor="#cbd5e1"),
        yaxis=dict(gridcolor="#f1f5f9", linecolor="#cbd5e1"),
    )
    return fig


def build_correlation_chart(data, features):
    # Produce a horizontal bar chart displaying Pearson correlation of features with SoH.
    corr_series = data[features].corrwith(data["SoH"]).sort_values()
    colors = ["#ef4444" if val < 0 else "#10b981" for val in corr_series.values]
    fig = go.Figure(
        go.Bar(
            x=corr_series.values,
            y=[f.replace("_", " ") for f in corr_series.index],
            orientation="h",
            marker=dict(color=colors, line=dict(width=1, color="#cbd5e1")),
            text=[f"{val:+.3f}" for val in corr_series.values],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Pearson Correlation: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=340,
        margin=dict(l=45, r=45, t=20, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        xaxis=dict(title="Pearson Correlation Coefficient", range=[-1.18, 1.18], gridcolor="#f1f5f9", linecolor="#cbd5e1"),
        yaxis=dict(gridcolor="#f1f5f9", linecolor="#cbd5e1"),
    )
    return fig


def build_actual_vs_pred_chart(data, eval_res):
    # Plot actual and predicted SoH curves highlighting the holdout test region.
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data["Cycle"],
            y=data["SoH"],
            mode="lines",
            name="Actual Measured SoH",
            line=dict(color="#0f172a", width=2.5),
            hovertemplate="<b>Cycle %{x}</b><br>Actual: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=data["Cycle"],
            y=eval_res["pred_insample"],
            mode="lines",
            name="In-Sample Model (Full 100%)",
            line=dict(color="#2563eb", width=2, dash="dot"),
            hovertemplate="<b>Cycle %{x}</b><br>In-Sample Pred: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=data["Cycle"],
            y=eval_res["pred_holdout_all"],
            mode="lines",
            name="Holdout Model (First 80% Train)",
            line=dict(color="#ea580c", width=2, dash="dash"),
            hovertemplate="<b>Cycle %{x}</b><br>Holdout Pred: %{y:.2f}%<extra></extra>",
        )
    )
    split_cycle = eval_res["split_cycle"]
    max_cycle = int(data["Cycle"].max())
    fig.add_vrect(
        x0=split_cycle,
        x1=max_cycle,
        fillcolor="#fef3c7",
        opacity=0.45,
        line_width=1,
        line_color="#f59e0b",
        annotation_text="Holdout Evaluation (Last 20% of Cycles)",
        annotation_position="top left",
        annotation_font=dict(color="#b45309", size=11),
    )
    fig.add_vline(
        x=84,
        line_dash="dot",
        line_color="#64748b",
        line_width=1.5,
        annotation_text="Sampling Change",
        annotation_position="bottom left",
        annotation_font=dict(color="#475569", size=10),
    )
    fig.update_layout(
        height=380,
        margin=dict(l=45, r=25, t=30, b=45),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        xaxis=dict(title="Discharge Cycle", gridcolor="#f1f5f9", linecolor="#cbd5e1"),
        yaxis=dict(title="State of Health (%)", gridcolor="#f1f5f9", linecolor="#cbd5e1"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_residual_chart(data, eval_res):
    # Create a residual diagnostic plot across discharge cycles with holdout shading.
    res_in = data["SoH"] - eval_res["pred_insample"]
    res_holdout = data["SoH"] - eval_res["pred_holdout_all"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data["Cycle"],
            y=res_in,
            mode="markers+lines",
            name="Residuals: In-Sample Fit",
            line=dict(color="#2563eb", width=1),
            marker=dict(size=4),
            hovertemplate="<b>Cycle %{x}</b><br>In-Sample Error: %{y:+.3f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=data["Cycle"],
            y=res_holdout,
            mode="markers+lines",
            name="Residuals: Holdout Model",
            line=dict(color="#ea580c", width=1, dash="dash"),
            marker=dict(size=4),
            hovertemplate="<b>Cycle %{x}</b><br>Holdout Error: %{y:+.3f}%<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_dash="solid", line_color="#0f172a", line_width=1.5)
    split_cycle = eval_res["split_cycle"]
    max_cycle = int(data["Cycle"].max())
    fig.add_vrect(
        x0=split_cycle,
        x1=max_cycle,
        fillcolor="#fef3c7",
        opacity=0.45,
        line_width=1,
        line_color="#f59e0b",
        annotation_text="Holdout Evaluation",
        annotation_position="top left",
        annotation_font=dict(color="#b45309", size=10),
    )
    fig.update_layout(
        height=320,
        margin=dict(l=45, r=25, t=30, b=45),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        xaxis=dict(title="Discharge Cycle", gridcolor="#f1f5f9", linecolor="#cbd5e1"),
        yaxis=dict(title="Residual Error (Actual - Pred, %)", gridcolor="#f1f5f9", linecolor="#cbd5e1"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_history_trend_chart(hist_df):
    # Create an interactive timeline chart of historical predictions saved in SQLite.
    sorted_df = hist_df.sort_values("id").reset_index(drop=True)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(range(1, len(sorted_df) + 1)),
            y=sorted_df["predicted_soh"],
            mode="lines+markers",
            name="Logged SoH",
            line=dict(color="#2563eb", width=2.5),
            marker=dict(size=8, color="#1d4ed8", symbol="diamond"),
            customdata=np.stack((sorted_df["id"], sorted_df["created_at"]), axis=-1),
            hovertemplate="<b>Scenario #%{x} (ID %{customdata[0]})</b><br>Logged: %{customdata[1]}<br>Predicted SoH: <b>%{y:.2f}%</b><extra></extra>",
        )
    )
    fig.add_hline(
        y=80,
        line_dash="dash",
        line_color="#dc2626",
        line_width=1.5,
        annotation_text="80% Threshold",
        annotation_position="bottom right",
    )
    fig.update_layout(
        height=320,
        margin=dict(l=45, r=25, t=30, b=45),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        xaxis=dict(title="Prediction Run Sequence", gridcolor="#f1f5f9", linecolor="#cbd5e1"),
        yaxis=dict(title="Predicted SoH (%)", gridcolor="#f1f5f9", linecolor="#cbd5e1"),
    )
    return fig


def sync_feature_slider(feature, ranges):
    # Synchronize slider widget value when the corresponding number input is updated.
    num_val = float(st.session_state[f"{feature}_num"])
    r = ranges[feature]
    clamped = max(r["pad_min"], min(r["pad_max"], num_val))
    st.session_state[f"{feature}_slider"] = clamped


def sync_feature_num(feature):
    # Synchronize number input widget value when the corresponding slider is adjusted.
    st.session_state[f"{feature}_num"] = float(st.session_state[f"{feature}_slider"])


def load_sample_row(data, features, ranges):
    # Sample a random dataset cycle and populate widget session state with its values.
    row = data.sample(1).iloc[0]
    for f in features:
        val = float(row[f])
        st.session_state[f"{f}_num"] = val
        st.session_state[f"{f}_slider"] = val
    st.session_state["sample_info"] = (
        f"Loaded real discharge Cycle {int(row['Cycle'])} (Actual measured SoH: {row['SoH']:.2f}%)."
    )


def render_kpi_card(title, value, subtitle, border_color, icon):
    # Render an executive-styled KPI metric card with custom border and typography.
    st.markdown(
        f"""
        <div style="background:#ffffff; border:1px solid #e2e8f0; border-top:4px solid {border_color};
                    border-radius:10px; padding:12px 14px; box-shadow:0 2px 6px rgba(0,0,0,0.03); margin-bottom:12px;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                <span style="font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:0.5px; color:#64748b;">{title}</span>
                <span style="font-size:15px;">{icon}</span>
            </div>
            <div style="font-size:22px; font-weight:800; color:#0f172a; margin-bottom:2px; font-family:Inter, sans-serif;">{value}</div>
            <div style="font-size:11px; color:#64748b;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview_tab(data, eval_res):
    # Render KPI cards, cycle slider, SoH degradation chart, and model documentation.
    st.markdown("### 📊 Lifecycle Health & Executive Performance Cockpit")
    st.markdown(
        "<p style='color:#64748b; font-size:13.5px; margin-top:-10px;'>"
        "High-level battery aging trajectory, degradation milestones, and true holdout test metrics at a glance."
        "</p>",
        unsafe_allow_html=True,
    )

    total_cycles = len(data)
    min_soh = data["SoH"].min()
    max_soh = data["SoH"].max()
    below_80_df = data[data["SoH"] < 80]
    cycles_below_80 = len(below_80_df)
    first_cycle_below_80 = int(below_80_df["Cycle"].iloc[0]) if not below_80_df.empty else "None"

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        render_kpi_card("Total Cycles", f"{total_cycles}", f"Cycle {int(data['Cycle'].min())} to {int(data['Cycle'].max())}", "#2563eb", "🔄")
    with k2:
        render_kpi_card("SoH Range", f"{min_soh:.1f}%–{max_soh:.0f}%", "Max to min capacity", "#7c3aed", "📉")
    with k3:
        render_kpi_card("Cycles < 80%", f"{cycles_below_80}", f"{cycles_below_80 / total_cycles:.0%} of full lifespan", "#d97706", "⚠️")
    with k4:
        render_kpi_card("First Sub-80%", f"Cycle {first_cycle_below_80}", "Crossed 80% EOL limit", "#ea580c", "🚨")
    with k5:
        render_kpi_card("Holdout MAE", f"{eval_res['mae_holdout']:.3f}%", "Unseen 20% test cycles", "#059669", "🎯")
    with k6:
        render_kpi_card("Holdout R²", f"{eval_res['r2_holdout']:.4f}", "Out-of-sample fit", "#0891b2", "✨")

    st.markdown(
        """
        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:10px 16px; margin: 10px 0 16px 0;">
            <div style="font-weight:600; font-size:13px; color:#334155; margin-bottom:4px;">🔍 Filter Battery Lifecycle Timeline:</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    min_c = int(data["Cycle"].min())
    max_c = int(data["Cycle"].max())
    cycle_slider = st.slider(
        "Interactive Cycle Range Filter",
        min_value=min_c,
        max_value=max_c,
        value=(min_c, max_c),
        step=2,
        label_visibility="collapsed",
    )

    soh_fig = build_soh_cycle_chart(data, cycle_slider[0], cycle_slider[1])
    st.plotly_chart(soh_fig, use_container_width=True)

    with st.expander("📘 About the Model, Dataset & Domain Assumptions (Click to expand)", expanded=True):
        st.markdown(
            """
            <div style="font-size:13.5px; line-height:1.6; color:#1e293b;">
            <ul>
                <li><b>What is State of Health (SoH)?</b> State of Health is defined as the discharge capacity divided by initial rated capacity:
                    $$\\text{SoH} = \\frac{Q_{\\text{discharge}}}{Q_{\\text{initial}}} \\times 100\\%$$
                </li>
                <li><b>Why the Model Works:</b> Linear regression acts as a direct capacity estimator because the product of
                    $$\\text{Average\\_Current} \\times \\text{Maximum\\_Time}$$ directly reconstructs total transferred charge ($Q = I \\cdot t$) during constant-current discharges.
                </li>
                <li><b>Testing Setup & Operational Bounds:</b> Data was collected from a single Li-ion cell operating under controlled $24^\\circ\\text{C}$ laboratory conditions across 168 discharge cycles. The model is <b>not validated</b> on other battery chemistries, cell form factors, or dynamic operating temperatures.
                </li>
                <li><b>Sampling Transition:</b> Between cycles 82 and 86, the data logger's sampling frequency changed from $18.7\\,\\text{s}$ to $9.4\\,\\text{s}$ per reading (marked on cycle graphs).
                </li>
                <li><b>SoH Dynamics:</b> Upward shifts in SoH (most prominent near cycle 313) are labeled as <b>jumps</b> (no speculative physical causes are asserted).
                </li>
                <li><b>Evaluation Methodology:</b> The saved pipeline in <code>models/soh_model.joblib</code> is an in-sample fit across all 168 cycles. True generalization metrics shown above are derived from an independent clone model fitted on the first 80% of cycles and scored on the remaining 20% holdout set.
                </li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_explore_tab(data, features):
    # Render feature exploration controls, cycle dynamics, scatter plot, and correlations.
    st.markdown("### 🔍 Feature Diagnostics & Degradation Dynamics")
    st.markdown(
        "<p style='color:#64748b; font-size:13.5px; margin-top:-10px;'>"
        "Investigate how individual electrical, temporal, and measurement features correlate with capacity loss across discharge cycles."
        "</p>",
        unsafe_allow_html=True,
    )

    selected_feature = st.selectbox(
        "Choose an Input Feature to Inspect:",
        options=features,
        format_func=lambda x: f"⚡ {x.replace('_', ' ')}",
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**Trajectory over Cycles: `{selected_feature.replace('_', ' ')}`**")
        fig_cycle = build_feature_cycle_chart(data, selected_feature)
        st.plotly_chart(fig_cycle, use_container_width=True)

    with col2:
        st.markdown(f"**SoH vs `{selected_feature.replace('_', ' ')}` (Coloured by Cycle)**")
        fig_scatter = build_feature_soh_scatter(data, selected_feature)
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("---")
    st.markdown("**Feature Pearson Correlation with State of Health (SoH)**")
    fig_corr = build_correlation_chart(data, features)
    st.plotly_chart(fig_corr, use_container_width=True)


def render_predict_tab(model, features, ranges, data):
    # Render interactive what-if inputs, validation feedback, gauge, and SQLite persistence.
    st.markdown("### ⚡ Interactive What-If Simulation & Scenario Forecasting")
    st.markdown(
        "<p style='color:#64748b; font-size:13.5px; margin-top:-10px;'>"
        "Adjust full-cycle discharge parameters to estimate battery State of Health with boundary protection."
        "</p>",
        unsafe_allow_html=True,
    )

    for f in features:
        if f"{f}_num" not in st.session_state:
            st.session_state[f"{f}_num"] = float(data[f].median())
        if f"{f}_slider" not in st.session_state:
            st.session_state[f"{f}_slider"] = float(data[f].median())

    btn_col, info_col = st.columns([1, 3])
    with btn_col:
        st.button("🎲 Load Sample Row", on_click=load_sample_row, args=(data, features, ranges), use_container_width=True)
    with info_col:
        if "sample_info" in st.session_state:
            st.info(st.session_state["sample_info"])

    left_panel, right_panel = st.columns([3, 2])

    with left_panel:
        st.markdown(
            """
            <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:16px; margin-bottom:14px; box-shadow:0 2px 6px rgba(0,0,0,0.02);">
                <span style="font-weight:700; color:#1e293b; font-size:14px;">🎛️ Discharge Cycle Feature Inputs</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        for i, f in enumerate(features):
            col = c1 if i % 2 == 0 else c2
            r = ranges[f]
            step_val = max(float((r["max"] - r["min"]) / 200.0), 1e-5)
            with col:
                st.markdown(
                    f"<div style='font-size:12px; font-weight:600; color:#334155; margin-bottom:2px;'>"
                    f"{f.replace('_', ' ')} <span style='font-size:10px; color:#94a3b8; font-weight:normal;'>[{r['min']:.3g} to {r['max']:.3g}]</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.number_input(
                    label=f"Number input for {f}",
                    key=f"{f}_num",
                    format="%.5f",
                    step=step_val,
                    label_visibility="collapsed",
                    on_change=sync_feature_slider,
                    args=(f, ranges),
                )
                st.slider(
                    label=f"Slider for {f}",
                    key=f"{f}_slider",
                    min_value=float(r["pad_min"]),
                    max_value=float(r["pad_max"]),
                    step=step_val,
                    label_visibility="collapsed",
                    on_change=sync_feature_num,
                    args=(f,),
                )

        predict_clicked = st.button("⚡ Predict SoH", type="primary", use_container_width=True)

    input_values = [float(st.session_state[f"{f}_num"]) for f in features]
    validation_error = validate_feature_inputs(input_values, features, ranges)

    if predict_clicked:
        if validation_error:
            st.session_state["predict_error"] = validation_error
            st.session_state.pop("current_prediction", None)
        else:
            st.session_state.pop("predict_error", None)
            input_df = pd.DataFrame([input_values], columns=features)
            pred_val = round(float(model.predict(input_df)[0]), 2)
            save_prediction(features, input_values, pred_val)
            st.session_state["current_prediction"] = pred_val

    with right_panel:
        st.markdown(
            """
            <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:16px; margin-bottom:14px; box-shadow:0 2px 6px rgba(0,0,0,0.02);">
                <span style="font-weight:700; color:#1e293b; font-size:14px;">🎯 Prediction Diagnostics</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if "predict_error" in st.session_state:
            st.error(st.session_state["predict_error"])
        elif "current_prediction" in st.session_state:
            soh_pred = st.session_state["current_prediction"]
            gauge_fig, label, badge_color = build_soh_gauge(soh_pred)
            st.plotly_chart(gauge_fig, use_container_width=True)
            st.markdown(
                f"<div style='text-align:center;margin-top:-15px;margin-bottom:14px;'>"
                f"<span style='background-color:{badge_color};color:white;padding:6px 16px;border-radius:20px;font-weight:700;font-size:15px;box-shadow:0 2px 6px rgba(0,0,0,0.1);'>"
                f"{label} Battery Health ({soh_pred:.2f}%)"
                f"</span></div>",
                unsafe_allow_html=True,
            )

            train_min = data["SoH"].min()
            train_max = data["SoH"].max()
            train_med = data["SoH"].median()
            st.markdown(
                f"""
                <div style='background-color:#f8fafc;border:1px solid #e2e8f0;border-left:4px solid #2563eb;border-radius:8px;padding:12px 14px;font-size:12.5px;line-height:1.5;'>
                <b>Training Distribution Benchmark:</b><br>
                • <b>Observed Training Span:</b> {train_min:.2f}% to {train_max:.2f}% (Median: {train_med:.2f}%)<br>
                • <b>Deviation from Baseline Median:</b> {soh_pred - train_med:+.2f}%<br>
                • <b>Reliability Assessment:</b> {'✅ In-Distribution (Interpolation Safe)' if train_min <= soh_pred <= train_max else '⚠️ Out-of-Distribution (Extrapolating Beyond Data)'}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("💡 Adjust inputs on the left and click **'🚀 Calculate State of Health'** to evaluate.")


def render_model_check_tab(data, eval_res):
    # Render comparative fit curves, residual diagnostic analysis, and performance metrics table.
    st.markdown("### 🧪 Model Validation & Generalization Audit")
    st.markdown(
        "<p style='color:#64748b; font-size:13.5px; margin-top:-10px;'>"
        "Rigorous verification separating in-sample training metrics from a strict 80/20 train/test holdout clone."
        "</p>",
        unsafe_allow_html=True,
    )

    st.markdown("**Actual vs Predicted State of Health across All Cycles**")
    fig_comp = build_actual_vs_pred_chart(data, eval_res)
    st.plotly_chart(fig_comp, use_container_width=True)

    st.markdown("**Residual Analysis ($e = \\text{SoH}_{\\text{actual}} - \\text{SoH}_{\\text{pred}}$)**")
    fig_res = build_residual_chart(data, eval_res)
    st.plotly_chart(fig_res, use_container_width=True)

    st.markdown("---")
    st.markdown("##### 📋 Quantitative Validation Scorecard")
    metrics_data = {
        "Metric": ["Mean Absolute Error (MAE)", "Coefficient of Determination (R²)", "Data Split Scope", "Sample Count"],
        "In-Sample Model": [
            f"{eval_res['mae_insample']:.4f}%",
            f"{eval_res['r2_insample']:.5f}",
            "Full Dataset (Cycles 2–614)",
            f"{len(data)} cycles",
        ],
        "Holdout Model (Unseen Test Set)": [
            f"{eval_res['mae_holdout']:.4f}%",
            f"{eval_res['r2_holdout']:.5f}",
            f"Final 20% (Cycles {eval_res['split_cycle']}–{int(data['Cycle'].max())})",
            f"{len(data) - eval_res['split_idx']} cycles",
        ],
    }
    st.table(pd.DataFrame(metrics_data))
    st.caption(
        "Academic Note: The saved model in `models/soh_model.joblib` was fitted on all 168 cycles, making in-sample metrics near-perfect. "
        "The holdout clone was fitted strictly on the first 80% (134 cycles) and evaluated on the final 20% (34 cycles), verifying true out-of-sample predictive capability."
    )


def render_history_tab(features):
    # Render logged predictions table, history trend, CSV export, and safe clear button.
    st.markdown("### 📜 Prediction Audit Trail & SQLite History")
    st.markdown(
        "<p style='color:#64748b; font-size:13.5px; margin-top:-10px;'>"
        "Review previously calculated what-if battery predictions saved in the local SQLite database."
        "</p>",
        unsafe_allow_html=True,
    )

    hist_df = load_history(features)

    if hist_df.empty:
        st.info("No predictions recorded in the SQLite database yet. Generate scenarios in the 'Predict' tab to see history.")
        return

    st.markdown(f"**Historical Predictions Trend ({len(hist_df)} scenarios logged)**")
    fig_hist = build_history_trend_chart(hist_df)
    st.plotly_chart(fig_hist, use_container_width=True)

    st.markdown("##### Logged Predictions Table")
    display_df = hist_df.copy()
    display_df["predicted_soh"] = display_df["predicted_soh"].apply(lambda x: f"{x:.2f}%")
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    act_col1, act_col2 = st.columns([1, 1])
    with act_col1:
        csv_bytes = hist_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Audit Trail as CSV",
            data=csv_bytes,
            file_name=f"ev_soh_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with act_col2:
        confirm_clear = st.checkbox("I confirm that I want to permanently delete all prediction history.")
        if st.button("🗑️ Clear History", type="secondary", disabled=not confirm_clear, use_container_width=True):
            clear_history()
            st.success("All prediction history successfully cleared.")
            st.rerun()


def main():
    # Configure dashboard page settings, inject styling, and wire top-level navigation tabs.
    st.set_page_config(
        page_title="EV Battery SoH Analytics",
        page_icon="🔋",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
        html, body, [class*="css"] { font-family: 'Inter', system-ui, -apple-system, sans-serif; }
        .block-container { padding-top: 1.25rem; padding-bottom: 2rem; max-width: 1300px; }
        div[data-testid="stTabs"] button { font-weight: 600; font-size: 14.5px; padding: 10px 18px; color: #475569; }
        div[data-testid="stTabs"] button[aria-selected="true"] { color: #2563eb !important; border-bottom: 3px solid #2563eb !important; }
        .stButton>button { border-radius: 8px; font-weight: 600; font-size: 14px; transition: all 0.2s ease; }
        .stButton>button:hover { transform: translateY(-1px); box-shadow: 0 4px 10px rgba(0,0,0,0.06); }
        div[data-baseweb="input"] { border-radius: 6px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div style="display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid #e2e8f0; padding-bottom:12px; margin-bottom:14px;">
            <div>
                <h2 style="margin:0; font-weight:800; color:#0f172a; font-size:26px; letter-spacing:-0.5px;">🔋 EV Battery State of Health (SoH) Analytics</h2>
                <div style="font-size:13.5px; color:#64748b; margin-top:2px;">Laboratory Li-ion Cell Degradation Modeling & Machine Learning Capacity Estimation</div>
            </div>
            <div style="text-align:right;">
                <span style="background:#eff6ff; color:#1d4ed8; border:1px solid #bfdbfe; font-size:11.5px; font-weight:600; padding:4px 10px; border-radius:12px;">24°C Constant-Current Discharges</span>
                <span style="background:#f1f5f9; color:#475569; border:1px solid #cbd5e1; font-size:11.5px; font-weight:600; padding:4px 10px; border-radius:12px; margin-left:6px;">168 Cycles</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model, features = load_model_and_features()
    data = load_dataset()
    ranges = compute_feature_ranges(data, features)
    eval_res = evaluate_models(data, features, model)
    init_db(features)

    tab_overview, tab_explore, tab_predict, tab_model, tab_history = st.tabs(
        [
            "📊 Overview",
            "🔍 Explore",
            "⚡ Predict (What-If)",
            "🧪 Model Check",
            "📜 History",
        ]
    )

    with tab_overview:
        render_overview_tab(data, eval_res)
    with tab_explore:
        render_explore_tab(data, features)
    with tab_predict:
        render_predict_tab(model, features, ranges, data)
    with tab_model:
        render_model_check_tab(data, eval_res)
    with tab_history:
        render_history_tab(features)


if __name__ == "__main__":
    main()
