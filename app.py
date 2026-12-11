from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).parent
HISTORY_PATH = ROOT / "coffee_feature_data.csv"
PREDICTIONS_PATH = ROOT / "test_predictions.csv"
SCORES_PATH = ROOT / "model_evaluation.csv"

st.set_page_config(
    page_title="ภาพรวมตลาดกาแฟ",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="collapsed",
)

with st.container(key="coffee_topbar"):
    brand_col, menu_col, mode_col = st.columns([4.5, 7.2, 1.8], gap="small")
    with brand_col:
        st.markdown('<div class="topbar-brand">☕ Global Coffee Price Analytics</div>', unsafe_allow_html=True)
    with menu_col:
        view = st.radio(
            "เมนูหลัก",
            ["ภาพรวม", "แนวโน้มราคา", "วิเคราะห์โมเดล", "ทดสอบย้อนหลัง"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with mode_col:
        dark_mode = st.toggle("โหมดมืด", key="dark_mode")

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
      .stApp, [data-testid="stAppViewContainer"] { background: var(--cream); color: var(--espresso); }
      [data-testid="stHeader"] { background: transparent; }
      [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none !important; }
      [data-testid="stMainMenu"], [data-testid="stToolbar"], button[aria-label="Fork"], button[title="Fork"] { display: none !important; }
      [data-testid="stMainBlockContainer"] { max-width: none; padding: 1rem clamp(1.25rem, 3vw, 3rem) 3rem; }
      .st-key-coffee_topbar { background: linear-gradient(105deg, #3b261c 0%, #5a3a28 100%); border: 1px solid #6d4b36; border-radius: 18px; box-shadow: 0 9px 25px rgba(42, 27, 18, .18); padding: .8rem 1.25rem; margin-bottom: 1.65rem; }
      .st-key-coffee_topbar [data-testid="stHorizontalBlock"] { align-items: center !important; }
      .st-key-coffee_topbar [data-testid="stElementContainer"] { width: 100% !important; min-width: 0 !important; }
      .st-key-coffee_topbar [data-testid="stMarkdownContainer"] p { color: #d9c4b0 !important; margin: 0; }
      .topbar-brand { color: #fff8f0; font: 700 clamp(1.28rem, 2.15vw, 1.85rem) Manrope, sans-serif; letter-spacing: -.035em; white-space: nowrap; }
      .st-key-coffee_topbar [data-testid="stWidgetLabel"], .st-key-coffee_topbar [data-testid="stWidgetLabel"] * { color: #eadbca !important; }
      .st-key-coffee_topbar [data-testid="stToggle"], .st-key-coffee_topbar [data-testid="stCheckbox"] { min-width: max-content; }
      .st-key-coffee_topbar [data-testid="stToggle"] label, .st-key-coffee_topbar [data-testid="stCheckbox"] label { white-space: nowrap; font-weight: 600; }
      .st-key-coffee_topbar [data-testid="stCheckbox"] label { color: #fbf5ed; display: flex; justify-content: center; align-items: center; gap: 10px; width: 100%; min-height: 48px; padding: 0 14px; border-radius: 999px; cursor: pointer; transition: background .18s ease; }
      .st-key-coffee_topbar [data-testid="stCheckbox"] label:hover { background: rgba(255, 248, 240, .12); }
      .st-key-coffee_topbar [data-testid="stCheckbox"] p { color: #fbf5ed; font-weight: 600; white-space: nowrap; margin: 0; }
      .st-key-coffee_topbar [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) [data-testid="stRadio"] { transform: translateY(6px); }
      .st-key-coffee_topbar [data-testid="stRadio"], .st-key-coffee_topbar [data-testid="stRadioGroup"] { width: 100% !important; max-width: none !important; }
      .st-key-coffee_topbar [data-testid="stRadio"] [role="radiogroup"] { display: flex; justify-content: stretch; align-items: center; gap: 8px; flex-wrap: nowrap; width: 100% !important; }
      .st-key-coffee_topbar [data-testid="stRadioGroup"] > div { flex: 1 1 0 !important; width: 0 !important; min-width: 0 !important; }
      .st-key-coffee_topbar [data-testid="stRadioOption"] { color: #eadbca !important; display: flex !important; justify-content: center; flex: 1 1 0; width: 100% !important; box-sizing: border-box; min-width: 0; min-height: 44px; padding: 0 10px; white-space: nowrap; }
      .st-key-coffee_topbar [data-testid="stRadioOption"] p { white-space: nowrap; font-size: 14px; margin: 0; }
      .st-key-coffee_topbar [data-testid="stRadioOption"]:hover { color: #fff8f0 !important; }
      .st-key-coffee_topbar [data-testid="stRadioOption"][data-selected="true"], .st-key-coffee_topbar [data-testid="stRadioOption"][data-selected="true"] * { color: #352116 !important; }
      .st-key-history_range [data-testid="stElementContainer"] { width: max-content !important; max-width: 100%; }
      .st-key-history_range [data-testid="stRadio"], .st-key-history_range [data-testid="stRadioGroup"] { width: max-content !important; max-width: 100%; }
      .st-key-history_range [data-testid="stRadioGroup"] { gap: 6px; padding: 5px; background: var(--paper); border: 1px solid var(--border); border-radius: 999px; box-shadow: 0 3px 10px rgba(76, 47, 31, .06); }
      .st-key-history_range [data-testid="stRadioGroup"] > div { flex: 0 0 auto !important; width: auto !important; }
      .st-key-history_range [data-testid="stRadioOption"] { flex: 0 0 auto !important; width: 86px !important; min-height: 40px; padding: 0 10px; }
      .st-key-history_range [data-testid="stRadioOption"] > div { display: flex; width: 100%; height: 100%; box-sizing: border-box; align-items: center !important; justify-content: center !important; }
      .st-key-history_range [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] { flex: 1 1 auto; display: flex; justify-content: center !important; margin: 0 auto; }
      .st-key-history_range [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] p { width: 100%; text-align: center !important; }
      @media (max-width: 960px) {
        .st-key-coffee_topbar [data-testid="stHorizontalBlock"] { display: grid !important; grid-template-columns: minmax(0, 1fr) auto; align-items: center; gap: .4rem .65rem; }
        .st-key-coffee_topbar [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) [data-testid="stRadio"] { transform: none; }
        .st-key-coffee_topbar [data-testid="stRadio"] [role="radiogroup"] { justify-content: space-between; overflow: visible; }
        .st-key-coffee_topbar [data-testid="stRadioGroup"] > div { flex: 1 1 0 !important; width: 0 !important; min-width: 0 !important; }
        .st-key-coffee_topbar [data-testid="stRadioOption"] { flex: 1 1 0; width: 100% !important; min-width: 0; padding: 0 8px; }
        .st-key-coffee_topbar [data-testid="stRadio"] [role="radiogroup"]::-webkit-scrollbar { display: none; }
        .st-key-coffee_topbar [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) { grid-column: 1; grid-row: 1; width: auto !important; min-width: 0; }
        .st-key-coffee_topbar [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) { grid-column: 1 / -1; grid-row: 2; width: auto !important; min-width: 0; }
        .st-key-coffee_topbar [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) { grid-column: 2; grid-row: 1; width: auto !important; min-width: 0; }
      }
      @media (max-width: 620px) {
        .st-key-coffee_topbar [data-testid="stRadio"] [role="radiogroup"] { justify-content: stretch; overflow: visible; }
        .st-key-coffee_topbar [data-testid="stRadioGroup"] > div { flex: 1 1 0 !important; width: 0 !important; min-width: 0 !important; }
        .st-key-coffee_topbar [data-testid="stRadioOption"] { width: 100% !important; flex: 1 1 0; min-width: 0; padding: 0 3px; }
        .st-key-coffee_topbar [data-testid="stRadioOption"] p { font-size: 12px; }
      }
      @media (max-width: 400px) {
        .st-key-coffee_topbar [data-testid="stRadio"] [role="radiogroup"] { justify-content: flex-start; overflow-x: auto; scrollbar-width: none; }
        .st-key-coffee_topbar [data-testid="stRadioGroup"] > div { flex: 0 0 auto !important; width: auto !important; min-width: max-content !important; }
        .st-key-coffee_topbar [data-testid="stRadioOption"] { width: auto !important; flex: 0 0 auto; min-width: max-content; padding: 0 10px; }
      }
      [data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] { gap: 5px; flex-wrap: nowrap; justify-content: center; align-items: center; width: 100%; }
      [data-testid="stMain"] [data-testid="stRadioOption"] {
        display: flex !important; align-items: center !important; justify-content: center; text-align: center; flex: 0 0 auto; background: transparent; border: 1px solid transparent;
        border-radius: 999px; color: var(--coffee); cursor: pointer; margin: 0; min-height: 44px;
        padding: 0 12px; transition: background .18s ease, transform .18s ease;
      }
      [data-testid="stMain"] [data-testid="stRadioOption"]:hover {
        background: rgba(184, 115, 63, .10); border-color: transparent; transform: translateY(-1px);
      }
      [data-testid="stMain"] [data-testid="stRadioOption"][data-selected="true"] {
        background: linear-gradient(100deg, #d5b18a, #c69768); border-color: transparent;
        box-shadow: 0 4px 12px rgba(76, 47, 31, .12); color: #352116; font-weight: 700;
      }
      [data-testid="stMain"] [data-testid="stRadioOption"][data-selected="true"] * { color: #352116; }
      [data-testid="stMain"] [data-testid="stRadioOption"] p { font-size: 14px; margin: 0; }
      [data-testid="stMain"] [data-testid="stRadioOption"] > div > div:first-child { display: none; }
      [data-testid="stMain"] [data-testid="stRadioOption"] > div { gap: 0; }
      h1, h2, h3 { font-family: Manrope, sans-serif; letter-spacing: -0.035em; color: var(--espresso); }
      h1 { padding-bottom: .15rem; font-size: clamp(2.3rem, 3.4vw, 3.2rem); }
      h2 { font-size: clamp(1.45rem, 2vw, 1.9rem); }
      div[data-testid="stMetric"] { background: var(--paper); border: 1px solid var(--border); border-radius: 15px; padding: 17px 19px; box-shadow: 0 5px 18px rgba(76, 47, 31, .055); }
      [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] * { color: var(--muted) !important; }
      label[data-testid="stMetricLabel"], label[data-testid="stMetricLabel"] * { color: var(--muted) !important; }
      div[data-testid="stMetricValue"] { color: var(--espresso); font-family: Manrope, sans-serif; }
      div[data-testid="stMetricDelta"], div[data-testid="stMetricDelta"] * { color: var(--coffee) !important; background: transparent !important; }
      .eyebrow { color: var(--caramel); font: 12px monospace; letter-spacing: .15em; text-transform: uppercase; margin-bottom: .35rem; }
      .note { color: var(--muted); font-size: 12px; }
      [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] { background: var(--paper); border: 1px solid var(--border); border-radius: 14px; padding: 6px; }
      [data-testid="stDownloadButton"] button, [data-testid="stBaseButton-secondary"] { border-radius: 9px; border-color: #cdb49c; color: var(--coffee); }
      [data-testid="stDownloadButton"] button { background: var(--paper) !important; border-color: var(--border) !important; color: var(--espresso) !important; font-weight: 700; }
      [data-testid="stDownloadButton"] button * { color: var(--espresso) !important; }
      [data-testid="stDownloadButton"] button:hover, [data-testid="stBaseButton-secondary"]:hover { border-color: var(--caramel); color: var(--espresso); }
      [data-testid="stRadio"] label { color: var(--coffee); }
    </style>
    """,
    unsafe_allow_html=True,
)

palette = {
    "espresso": "#3b261c" if not dark_mode else "#f4e8dc",
    "coffee": "#6f4e37" if not dark_mode else "#dfb990",
    "caramel": "#b8733f" if not dark_mode else "#e0a66f",
    "latte": "#d5b18a",
    "cream": "#f6f0e7" if not dark_mode else "#211a16",
    "paper": "#fffdf9" if not dark_mode else "#30251f",
    "border": "#e9ddd0" if not dark_mode else "#554438",
    "muted": "#837366" if not dark_mode else "#c2ad9b",
}
st.markdown(
    "<style>:root { " + "; ".join(f"--{name}: {value}" for name, value in palette.items()) + " }</style>",
    unsafe_allow_html=True,
)
plot_bg = palette["paper"]
plot_text = "#59483b" if not dark_mode else "#eadbca"
plot_grid = "#eadfd3" if not dark_mode else "#554438"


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

page_headers = {
    "ภาพรวม": ("วิเคราะห์ตลาดกาแฟ · รายงานประจำวัน", "ภาพรวมตลาดกาแฟ", "ติดตามราคา แนวโน้ม และผลการประเมินโมเดลพยากรณ์"),
    "แนวโน้มราคา": ("วิเคราะห์ตลาดกาแฟ · แนวโน้ม", "แนวโน้มราคากาแฟ", "ดูการเปลี่ยนแปลงราคาตามช่วงเวลาที่เลือก"),
    "วิเคราะห์โมเดล": ("วิเคราะห์ตลาดกาแฟ · ประสิทธิภาพโมเดล", "วิเคราะห์โมเดล", "เปรียบเทียบผลและตัวชี้วัดของโมเดลพยากรณ์"),
    "ทดสอบย้อนหลัง": ("วิเคราะห์ตลาดกาแฟ · ทดสอบย้อนหลัง", "ทดสอบย้อนหลัง", "เทียบราคาจริงกับผลพยากรณ์ของโมเดลที่เลือก"),
}
eyebrow, page_title, page_description = page_headers[view]
st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
st.title(page_title)
st.caption(page_description)

if view == "ภาพรวม":
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("ราคาปิดล่าสุด", f"{latest['Close']:,.2f}", help="หน่วยราคาตามชุดข้อมูลต้นทาง ซึ่งไม่ได้ระบุสกุลเงินหรือหน่วยสัญญา")
    k2.metric("การเปลี่ยนแปลงรายวัน", f"{change_pct:+.2f}%", f"{change:+,.2f} จากวันก่อน")
    k3.metric("โมเดลคลาดเคลื่อนต่ำสุด", f"{best['MAE']:.2f}", str(best["Model"]))
    k4.metric("ค่า R² สูงสุด", f"{best_r2['R2 Score']:.3f}", str(best_r2["Model"]))

    st.subheader("ประวัติราคากาแฟ")
    periods = {"3 เดือน": 90, "1 ปี": 365, "ทั้งหมด": None}
    with st.container(key="history_range"):
        period_label = st.radio("Date range", list(periods), horizontal=True, label_visibility="collapsed")
    cutoff = None if periods[period_label] is None else latest["Date"] - pd.Timedelta(days=periods[period_label])
    chart_data = history if cutoff is None else history[history["Date"] >= cutoff]
    chart = go.Figure()
    chart.add_trace(go.Scatter(
        x=chart_data["Date"], y=chart_data["Close"], mode="lines", name="Closing price",
        line={"color": palette["coffee"], "width": 2.5}, fill="tozeroy", fillcolor="rgba(223,185,144,.12)" if dark_mode else "rgba(111,78,55,.10)",
        hovertemplate="%{x|%d %b %Y}<br>Close: %{y:,.2f}<extra></extra>",
    ))
    chart.update_layout(
        height=430, margin={"l": 0, "r": 10, "t": 15, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=plot_bg,
        font={"family": "DM Sans, sans-serif", "color": plot_text},
        xaxis={"showgrid": False, "title": None},
        yaxis={"gridcolor": plot_grid, "title": "หน่วยราคาตามชุดข้อมูล", "zerolinecolor": plot_grid},
        legend={"orientation": "h", "y": 1.08, "x": 0},
    )
    st.plotly_chart(chart, width="stretch")
    st.subheader("ตารางเปรียบเทียบโมเดล")
    st.dataframe(
        scores.rename(columns={"Model": "Model", "MAE": "MAE ↓", "RMSE": "RMSE", "MAPE (%)": "MAPE (%)", "R2 Score": "R²"}),
        hide_index=True,
        width="stretch",
        column_config={"MAE ↓": st.column_config.NumberColumn(format="%.3f"), "RMSE": st.column_config.NumberColumn(format="%.3f"), "MAPE (%)": st.column_config.NumberColumn(format="%.2f%%"), "R²": st.column_config.NumberColumn(format="%.3f")},
    )

elif view == "แนวโน้มราคา":
    min_date, max_date = history["Date"].min().date(), history["Date"].max().date()
    selected_dates = st.date_input("เลือกช่วงวันที่", value=(max(min_date, max_date - pd.Timedelta(days=365)), max_date), min_value=min_date, max_value=max_date)
    if isinstance(selected_dates, tuple):
        if len(selected_dates) == 2:
            start, end = pd.Timestamp(selected_dates[0]), pd.Timestamp(selected_dates[1])
        elif len(selected_dates) == 1:
            start, end = pd.Timestamp(selected_dates[0]), pd.Timestamp(max_date)
        else:
            start, end = pd.Timestamp(min_date), pd.Timestamp(max_date)
    else:
        start = end = pd.Timestamp(selected_dates)
    filtered = history[history["Date"].between(start, end)]
    st.caption(f"ข้อมูล {len(filtered):,} รายการ · {filtered['Date'].min():%d %b %Y} – {filtered['Date'].max():%d %b %Y}")
    trend = go.Figure(go.Scatter(x=filtered["Date"], y=filtered["Close"], mode="lines", name="Closing price", line={"color": palette["coffee"], "width": 2.5}, fill="tozeroy", fillcolor="rgba(223,185,144,.10)" if dark_mode else "rgba(111,78,55,.08)"))
    trend.update_layout(height=520, margin={"l": 0, "r": 10, "t": 20, "b": 0}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=plot_bg, font={"color": plot_text}, yaxis_title="หน่วยราคาตามชุดข้อมูล", xaxis_title=None, yaxis={"gridcolor": plot_grid})
    st.plotly_chart(trend, width="stretch")
    st.download_button("ดาวน์โหลดข้อมูลราคาที่เลือก", filtered[["Date", "Close", "Volume"]].to_csv(index=False).encode("utf-8"), "coffee-price-history.csv", "text/csv")

elif view == "วิเคราะห์โมเดล":
    st.subheader("ผลการวิเคราะห์โมเดล")
    st.write("เปรียบเทียบความแม่นยำของโมเดลทั้งสามจากข้อมูลทดสอบ")
    st.dataframe(scores.rename(columns={"MAPE (%)": "MAPE (%)", "R2 Score": "R²"}), hide_index=True, width="stretch")
    left, right = st.columns(2)
    left.metric("ค่า MAE ต่ำสุด", f"{best['MAE']:.3f}", str(best["Model"]))
    right.metric("ค่า R² สูงสุด", f"{best_r2['R2 Score']:.3f}", str(best_r2["Model"]))
    st.info("ค่า MAE, RMSE และ MAPE ที่ต่ำ หมายถึงความคลาดเคลื่อนน้อย ส่วนค่า R² ที่ใกล้ 1 หมายถึงโมเดลอธิบายข้อมูลทดสอบได้ดี")

else:
    model = st.selectbox("เลือกโมเดลพยากรณ์", scores["Model"].tolist(), index=scores["Model"].tolist().index(str(best["Model"])))
    selected_score = scores.loc[scores["Model"] == model].iloc[0]
    st.caption(f"ข้อมูลทดสอบ {len(predictions):,} รายการ · {predictions['Date'].min():%d %b %Y} – {predictions['Date'].max():%d %b %Y}")
    b1, b2, b3 = st.columns(3)
    b1.metric("ค่าคลาดเคลื่อนเฉลี่ย (MAE)", f"{selected_score['MAE']:.3f}")
    b2.metric("รากที่สองของค่าเฉลี่ยกำลังสอง (RMSE)", f"{selected_score['RMSE']:.3f}")
    b3.metric("เปอร์เซ็นต์ความคลาดเคลื่อน (MAPE)", f"{selected_score['MAPE (%)']:.2f}%")
    backtest = go.Figure()
    backtest.add_trace(go.Scatter(x=predictions["Date"], y=predictions["Actual_Price"], mode="lines", name="Actual close", line={"color": palette["coffee"], "width": 2.4}))
    backtest.add_trace(go.Scatter(x=predictions["Date"], y=predictions[model], mode="lines", name=model, line={"color": palette["caramel"], "width": 1.9, "dash": "dash"}))
    backtest.update_layout(height=520, margin={"l": 0, "r": 10, "t": 20, "b": 0}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=plot_bg, font={"color": plot_text}, yaxis_title="หน่วยราคาตามชุดข้อมูล", xaxis_title=None, yaxis={"gridcolor": plot_grid}, legend={"orientation": "h", "y": 1.08, "x": 0})
    st.plotly_chart(backtest, width="stretch")
    st.download_button("ดาวน์โหลดข้อมูลทดสอบ", predictions.to_csv(index=False).encode("utf-8"), "coffee-model-backtest.csv", "text/csv")

st.divider()
st.caption("แหล่งข้อมูล: ชุดข้อมูลราคากาแฟและผลพยากรณ์ของโมเดล · ไฟล์ต้นทางไม่ได้ระบุสกุลเงินและหน่วยราคา")

