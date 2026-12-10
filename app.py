from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).parent
HISTORY_PATH = ROOT / "coffee_feature_data.csv"
PREDICTIONS_PATH = ROOT / "test_predictions.csv"
SCORES_PATH = ROOT / "model_evaluation.csv"

st.set_page_config(
    page_title="Coffee Market Overview",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
      :root { --espresso: #3b261c; --coffee: #6f4e37; --caramel: #b8733f; --latte: #d5b18a; --cream: #f6f0e7; --paper: #fffdf9; --border: #e9ddd0; --muted: #837366; }
      .stApp, [data-testid="stAppViewContainer"] { background: var(--cream); color: var(--espresso); }
      [data-testid="stHeader"] { background: transparent; }
      [data-testid="stSidebar"] { background: linear-gradient(180deg, #3b261c 0%, #513627 100%); border-right: 1px solid #6d4b36; }
      [data-testid="stSidebar"] * { color: #fbf5ed; }
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #d8c5b3; }
      [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] { gap: 7px; }
      [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label {
        align-items: center; background: rgba(255, 253, 249, .045); border: 1px solid rgba(255, 253, 249, .10);
        border-radius: 11px; color: #eadbca; cursor: pointer; margin: 0; min-height: 43px;
        padding: 0 12px; transition: background .18s ease, border-color .18s ease, transform .18s ease;
      }
      [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label:hover {
        background: rgba(255, 253, 249, .11); border-color: rgba(213, 177, 138, .48); transform: translateX(2px);
      }
      [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) {
        background: linear-gradient(100deg, #d5b18a, #c69768); border-color: #e3c6a5;
        box-shadow: 0 4px 12px rgba(24, 13, 8, .18); color: #352116; font-weight: 700;
      }
      [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label > div:first-child { display: none; }
      [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label p { font-size: 14px; margin: 0; }
      [data-testid="stSidebar"] [data-testid="stRadio"] [data-testid="stWidgetLabel"] { color: #d5b18a; font-size: 10px; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; }
      h1, h2, h3 { font-family: Manrope, sans-serif; letter-spacing: -0.035em; color: var(--espresso); }
      h1 { padding-bottom: .15rem; }
      div[data-testid="stMetric"] { background: var(--paper); border: 1px solid var(--border); border-radius: 15px; padding: 17px 19px; box-shadow: 0 5px 18px rgba(76, 47, 31, .055); }
      div[data-testid="stMetricLabel"] { color: var(--muted); }
      div[data-testid="stMetricValue"] { color: var(--espresso); font-family: Manrope, sans-serif; }
      div[data-testid="stMetricDelta"] { color: var(--coffee); }
      .eyebrow { color: var(--caramel); font: 11px monospace; letter-spacing: .15em; text-transform: uppercase; margin-bottom: .35rem; }
      .note { color: var(--muted); font-size: 12px; }
      [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] { background: var(--paper); border: 1px solid var(--border); border-radius: 14px; padding: 6px; }
      [data-testid="stDownloadButton"] button, [data-testid="stBaseButton-secondary"] { border-radius: 9px; border-color: #cdb49c; color: var(--coffee); }
      [data-testid="stDownloadButton"] button:hover, [data-testid="stBaseButton-secondary"]:hover { border-color: var(--caramel); color: var(--espresso); }
      [data-testid="stRadio"] label { color: var(--coffee); }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    history = pd.read_csv(HISTORY_PATH, parse_dates=["Date"])
    predictions = pd.read_csv(PREDICTIONS_PATH, parse_dates=["Date"])
    scores = pd.read_csv(SCORES_PATH)
    return history, predictions, scores


try:
    history, predictions, scores = load_data()
except (FileNotFoundError, pd.errors.ParserError) as exc:
    st.error(f"Could not load the dashboard data: {exc}")
    st.stop()

history = history.sort_values("Date").reset_index(drop=True)
predictions = predictions.sort_values("Date").reset_index(drop=True)
scores = scores.sort_values("MAE").reset_index(drop=True)
latest = history.iloc[-1]
prior = history.iloc[-2]
change = float(latest["Close"] - prior["Close"])
change_pct = change / float(prior["Close"]) * 100
best = scores.iloc[0]
best_r2 = scores.loc[scores["R2 Score"].idxmax()]

with st.sidebar:
    st.markdown("## ☕ BEANSTONE")
    st.caption("MARKET INTELLIGENCE")
    view = st.radio(
        "WORKSPACE",
        ["Overview", "Market trends", "Model insights", "Backtest"],
        label_visibility="visible",
    )
    st.divider()
    st.caption(f"Data through {latest['Date']:%d %b %Y}")

st.markdown('<div class="eyebrow">Commodity research · Daily brief</div>', unsafe_allow_html=True)
st.title("Coffee market overview")
st.caption("Price history, model performance, and out-of-sample predictions.")

if view == "Overview":
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Latest close", f"{latest['Close']:,.2f}", help="Price in the dataset's units; the source file does not specify a currency or contract unit.")
    k2.metric("Daily move", f"{change_pct:+.2f}%", f"{change:+,.2f} vs. prior close")
    k3.metric("Best model MAE", f"{best['MAE']:.2f}", str(best["Model"]))
    k4.metric("Best test R²", f"{best_r2['R2 Score']:.3f}", str(best_r2["Model"]))

    st.subheader("Coffee price history")
    periods = {"3M": 90, "1Y": 365, "All": None}
    period_label = st.radio("Date range", list(periods), horizontal=True, label_visibility="collapsed")
    cutoff = None if periods[period_label] is None else latest["Date"] - pd.Timedelta(days=periods[period_label])
    chart_data = history if cutoff is None else history[history["Date"] >= cutoff]
    chart = go.Figure()
    chart.add_trace(go.Scatter(
        x=chart_data["Date"], y=chart_data["Close"], mode="lines", name="Closing price",
        line={"color": "#6f4e37", "width": 2.5}, fill="tozeroy", fillcolor="rgba(111,78,55,.10)",
        hovertemplate="%{x|%d %b %Y}<br>Close: %{y:,.2f}<extra></extra>",
    ))
    chart.update_layout(
        height=360, margin={"l": 0, "r": 10, "t": 15, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fffdf9",
        font={"family": "DM Sans, sans-serif", "color": "#59483b"},
        xaxis={"showgrid": False, "title": None},
        yaxis={"gridcolor": "#eadfd3", "title": "Dataset price units", "zerolinecolor": "#eadfd3"},
        legend={"orientation": "h", "y": 1.08, "x": 0},
    )
    st.plotly_chart(chart, width="stretch")
    st.subheader("Model scorecard")
    st.dataframe(
        scores.rename(columns={"Model": "Model", "MAE": "MAE ↓", "RMSE": "RMSE", "MAPE (%)": "MAPE (%)", "R2 Score": "R²"}),
        hide_index=True,
        width="stretch",
        column_config={"MAE ↓": st.column_config.NumberColumn(format="%.3f"), "RMSE": st.column_config.NumberColumn(format="%.3f"), "MAPE (%)": st.column_config.NumberColumn(format="%.2f%%"), "R²": st.column_config.NumberColumn(format="%.3f")},
    )

elif view == "Market trends":
    st.subheader("Market trends")
    min_date, max_date = history["Date"].min().date(), history["Date"].max().date()
    selected_dates = st.date_input("Choose a date range", value=(max(min_date, max_date - pd.Timedelta(days=365)), max_date), min_value=min_date, max_value=max_date)
    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        start, end = pd.Timestamp(selected_dates[0]), pd.Timestamp(selected_dates[1])
        filtered = history[history["Date"].between(start, end)]
    else:
        filtered = history
    st.caption(f"{len(filtered):,} observations · {filtered['Date'].min():%d %b %Y} – {filtered['Date'].max():%d %b %Y}")
    trend = go.Figure(go.Scatter(x=filtered["Date"], y=filtered["Close"], mode="lines", name="Closing price", line={"color": "#6f4e37", "width": 2.5}, fill="tozeroy", fillcolor="rgba(111,78,55,.08)"))
    trend.update_layout(height=470, margin={"l": 0, "r": 10, "t": 20, "b": 0}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fffdf9", font={"color": "#59483b"}, yaxis_title="Dataset price units", xaxis_title=None, yaxis={"gridcolor": "#eadfd3"})
    st.plotly_chart(trend, width="stretch")
    st.download_button("Download filtered history", filtered[["Date", "Close", "Volume"]].to_csv(index=False).encode("utf-8"), "coffee-price-history.csv", "text/csv")

elif view == "Model insights":
    st.subheader("Model insights")
    st.write("Scores below compare the three models on the held-out test observations.")
    st.dataframe(scores.rename(columns={"MAPE (%)": "MAPE (%)", "R2 Score": "R²"}), hide_index=True, width="stretch")
    left, right = st.columns(2)
    left.metric("Lowest MAE", f"{best['MAE']:.3f}", str(best["Model"]))
    right.metric("Highest R²", f"{best_r2['R2 Score']:.3f}", str(best_r2["Model"]))
    st.info("Lower MAE, RMSE and MAPE indicate smaller prediction errors. R² closer to 1 indicates a stronger fit on this test set.")

else:
    st.subheader("Backtest: predicted vs. actual")
    model = st.selectbox("Prediction model", scores["Model"].tolist(), index=scores["Model"].tolist().index(str(best["Model"])))
    selected_score = scores.loc[scores["Model"] == model].iloc[0]
    st.caption(f"{len(predictions):,} test observations · {predictions['Date'].min():%d %b %Y} – {predictions['Date'].max():%d %b %Y}")
    b1, b2, b3 = st.columns(3)
    b1.metric("MAE", f"{selected_score['MAE']:.3f}")
    b2.metric("RMSE", f"{selected_score['RMSE']:.3f}")
    b3.metric("MAPE", f"{selected_score['MAPE (%)']:.2f}%")
    backtest = go.Figure()
    backtest.add_trace(go.Scatter(x=predictions["Date"], y=predictions["Actual_Price"], mode="lines", name="Actual close", line={"color": "#6f4e37", "width": 2.4}))
    backtest.add_trace(go.Scatter(x=predictions["Date"], y=predictions[model], mode="lines", name=model, line={"color": "#c47a45", "width": 1.9, "dash": "dash"}))
    backtest.update_layout(height=430, margin={"l": 0, "r": 10, "t": 20, "b": 0}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fffdf9", font={"color": "#59483b"}, yaxis_title="Dataset price units", xaxis_title=None, yaxis={"gridcolor": "#eadfd3"}, legend={"orientation": "h", "y": 1.08, "x": 0})
    st.plotly_chart(backtest, width="stretch")
    st.download_button("Download backtest data", predictions.to_csv(index=False).encode("utf-8"), "coffee-model-backtest.csv", "text/csv")

st.divider()
st.caption("Source: project coffee price dataset and held-out model predictions. Currency and price unit are not specified in the supplied data files.")

