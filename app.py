
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import json
import re
from pathlib import Path

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "coffee_forecasting_output"
HTML_PATH = ROOT / "dashboard_template.html"

st.set_page_config(
    page_title="Global Coffee Price Analytics",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
    <style>
        .block-container {
            padding: 0 !important;
            max-width: 100% !important;
        }

        header[data-testid="stHeader"] {
            display: none !important;
        }

        iframe {
            display: block;
            border: none;
        }
    </style>
""", unsafe_allow_html=True)


# =========================================================
# 2. HELPER FUNCTIONS
# =========================================================

def normalize_name(name):
    """ปรับชื่อคอลัมน์ให้เปรียบเทียบได้ง่าย"""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_col(df, candidates):
    """ค้นหาชื่อคอลัมน์โดยเทียบชื่อแบบไม่สนตัวพิมพ์และสัญลักษณ์"""

    clean_cols = {
        normalize_name(col): col
        for col in df.columns
    }

    for candidate in candidates:
        key = normalize_name(candidate)

        if key in clean_cols:
            return clean_cols[key]

    raise ValueError(
        f"ไม่พบคอลัมน์ {candidates} "
        f"คอลัมน์ที่มีอยู่: {list(df.columns)}"
    )


def safe_float(value, default=None):
    """แปลงค่าเป็นตัวเลขอย่างปลอดภัย"""

    try:
        result = float(value)

        if not np.isfinite(result):
            return default

        return round(result, 2)

    except (ValueError, TypeError):
        return default


def safe_percent(current, previous):
    """คำนวณเปอร์เซ็นต์โดยป้องกันการหารด้วยศูนย์"""

    current = safe_float(current)
    previous = safe_float(previous)

    if current is None or previous is None or previous == 0:
        return None

    return round(((current - previous) / previous) * 100, 2)


def format_date(value):
    """จัดรูปแบบวันที่"""

    date_value = pd.to_datetime(value, errors="coerce")

    if pd.isna(date_value):
        return "N/A"

    return date_value.strftime("%b %d, %Y")


def clean_numeric_list(series):
    """แปลงข้อมูลตัวเลขเป็น List สำหรับ JavaScript"""

    values = pd.to_numeric(series, errors="coerce")

    return [
        safe_float(value)
        for value in values
    ]


def read_csv_checked(filename):
    """อ่าน CSV และตรวจสอบว่าไฟล์มีข้อมูลหรือไม่"""

    file_path = DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"ไม่พบไฟล์: {file_path}"
        )

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError(
            f"ไฟล์ {filename} ไม่มีข้อมูล"
        )

    return df


# =========================================================
# 3. PREPARE DASHBOARD DATA
# =========================================================

@st.cache_data
def prepare_dashboard_json():

    # -----------------------------------------------------
    # 3.1 อ่านไฟล์ข้อมูล
    # -----------------------------------------------------

    feat_df = read_csv_checked("coffee_feature_data.csv")
    eval_df = read_csv_checked("model_evaluation.csv")
    fc_df = read_csv_checked("latest_forecast.csv")
    test_df = read_csv_checked("test_predictions.csv")

    # -----------------------------------------------------
    # 3.2 เตรียมข้อมูลราคากาแฟ
    # -----------------------------------------------------

    date_col = find_col(
        feat_df,
        ["Date", "Timestamp", "ds", "Time"]
    )

    price_col = find_col(
        feat_df,
        ["Close"]
    )

    feat_df[date_col] = pd.to_datetime(
        feat_df[date_col],
        errors="coerce"
    )

    feat_df[price_col] = pd.to_numeric(
        feat_df[price_col],
        errors="coerce"
    )

    feat_df = (
        feat_df
        .dropna(subset=[date_col, price_col])
        .sort_values(date_col)
        .drop_duplicates(subset=[date_col], keep="last")
        .reset_index(drop=True)
    )

    if len(feat_df) < 2:
        raise ValueError(
            "ข้อมูลราคากาแฟมีน้อยเกินไป ต้องมีอย่างน้อย 2 แถว"
        )

    # -----------------------------------------------------
    # 3.3 คำนวณราคาล่าสุดและการเปลี่ยนแปลงรายวัน
    # -----------------------------------------------------

    latest_row = feat_df.iloc[-1]
    previous_row = feat_df.iloc[-2]

    latest_price = float(latest_row[price_col])
    previous_price = float(previous_row[price_col])

    latest_date = latest_row[date_col]

    daily_pct = safe_percent(
        latest_price,
        previous_price
    )

    # -----------------------------------------------------
    # 3.4 คำนวณการเปลี่ยนแปลงในรอบ 1 ปี
    # -----------------------------------------------------

    one_year_ago = latest_date - pd.Timedelta(days=365)

    past_1y = feat_df[
        feat_df[date_col] <= one_year_ago
    ]

    if not past_1y.empty:
        price_1y = float(past_1y.iloc[-1][price_col])
        yoy_pct = safe_percent(latest_price, price_1y)
    else:
        yoy_pct = None

    # -----------------------------------------------------
    # 3.5 คำนวณราคาสูงสุดและต่ำสุดในช่วง 5 ปี
    # -----------------------------------------------------

    five_years_ago = latest_date - pd.DateOffset(years=5)

    df_5y = feat_df[
        feat_df[date_col] >= five_years_ago
    ].copy()

    if df_5y.empty:
        df_5y = feat_df.copy()

    max_idx = df_5y[price_col].idxmax()
    min_idx = df_5y[price_col].idxmin()

    max_5y_price = safe_float(
        df_5y.loc[max_idx, price_col]
    )

    min_5y_price = safe_float(
        df_5y.loc[min_idx, price_col]
    )

    max_5y_date = format_date(
        df_5y.loc[max_idx, date_col]
    )

    min_5y_date = format_date(
        df_5y.loc[min_idx, date_col]
    )

    # -----------------------------------------------------
    # 3.6 คำนวณราคาเฉลี่ยรายเดือน
    # -----------------------------------------------------

    # ใช้ M เพื่อรองรับ pandas หลายเวอร์ชัน
    monthly_df = (
        feat_df
        .set_index(date_col)[price_col]
        .resample("ME")
        .mean()
        .dropna()
        .reset_index()
    )

    monthly_list = [
        {
            "month": row[date_col].strftime("%b %Y"),
            "avg_price": safe_float(row[price_col])
        }
        for _, row in monthly_df.iterrows()
    ]

    latest_monthly_avg = (
        monthly_list[-1]["avg_price"]
        if monthly_list else None
    )

    latest_month_label = (
        monthly_list[-1]["month"]
        if monthly_list else "N/A"
    )

    # -----------------------------------------------------
    # 3.7 เตรียมข้อมูล Historical Price
    # -----------------------------------------------------

    history_list = [
        {
            "date": row[date_col].strftime("%Y-%m-%d"),
            "price": safe_float(row[price_col])
        }
        for _, row in feat_df.iterrows()
    ]

    # =====================================================
    # 4. MODEL EVALUATION
    # =====================================================

    model_col = find_col(
        eval_df,
        ["Model"]
    )

    mae_col = find_col(
        eval_df,
        ["MAE"]
    )

    rmse_col = find_col(
        eval_df,
        ["RMSE"]
    )

    mape_col = find_col(
        eval_df,
        ["MAPE"]
    )

    r2_col = find_col(
        eval_df,
        ["R2 Score", "R2"]
    )

    for col in [mae_col, rmse_col, mape_col, r2_col]:
        eval_df[col] = pd.to_numeric(
            eval_df[col].astype(str).str.replace(
                "%", "", regex=False
            ),
            errors="coerce"
        )

    eval_df = eval_df.dropna(
        subset=[model_col, mae_col, rmse_col, r2_col]
    )

    eval_df = (
        eval_df
        .sort_values(mae_col, ascending=True)
        .reset_index(drop=True)
    )

    if eval_df.empty:
        raise ValueError(
            "ไม่พบข้อมูลผลการประเมินโมเดลที่สมบูรณ์"
        )

    models_list = []

    for _, row in eval_df.iterrows():

        mape_value = safe_float(row[mape_col])

        if mape_value is None:
            mape_str = "N/A"
        else:
            # ค่า MAPE จาก Colab เป็นเปอร์เซ็นต์อยู่แล้ว
            # จึงไม่ต้องคูณ 100 ซ้ำ
            mape_str = f"{mape_value:.2f}%"

        models_list.append({
            "Model": str(row[model_col]),
            "MAE": safe_float(row[mae_col]),
            "RMSE": safe_float(row[rmse_col]),
            "MAPE": mape_str,
            "R2": safe_float(row[r2_col])
        })

    # โมเดลที่มี MAE ต่ำที่สุด
    best_model = models_list[0]


    # =====================================================
    # 5. LATEST FORECAST
    # =====================================================

    latest_fc_date_col = find_col(
        fc_df,
        ["Latest_Date"]
    )

    latest_close_col = find_col(
        fc_df,
        ["Latest_Close"]
    )

    pred_close_col = find_col(
        fc_df,
        ["Predicted_Next_Day_Close"]
    )

    pred_ret_col = find_col(
        fc_df,
        ["Predicted_Return"]
    )

    selected_model_col = find_col(
        fc_df,
        ["Selected_Model"]
    )

    fc_row = fc_df.iloc[0]

    # อ่านวันที่ล่าสุด
    base_date = pd.to_datetime(
        fc_row[latest_fc_date_col],
        errors="coerce"
    )

    if pd.isna(base_date):
        raise ValueError(
            "ไม่สามารถอ่านวันที่จาก latest_forecast.csv ได้"
        )

    base_dt_str = format_date(base_date)

    # อ่านราคาปิดล่าสุด
    forecast_latest_close = safe_float(
        fc_row[latest_close_col]
    )

    if forecast_latest_close is None:
        forecast_latest_close = latest_price

    # อ่านผลตอบแทนที่โมเดลพยากรณ์
    predicted_return = safe_float(
        fc_row[pred_ret_col]
    )

    # อ่านราคาพยากรณ์โดยตรงก่อน
    next_day_price = safe_float(
        fc_row[pred_close_col]
    )

    # หากราคาพยากรณ์ไม่ใช่ตัวเลขเดี่ยว
    # ให้คำนวณจาก Latest_Close และ Predicted_Return
    if next_day_price is None:

        if predicted_return is None:
            raise ValueError(
                "ไม่สามารถอ่านราคาพยากรณ์หรือผลตอบแทน "
                "จาก latest_forecast.csv ได้"
            )

        next_day_price = round(
            forecast_latest_close * (1 + predicted_return),
            2
        )

    # ตรวจสอบราคาพยากรณ์
    if not np.isfinite(next_day_price) or next_day_price <= 0:
        raise ValueError(
            "ราคาที่พยากรณ์ไม่ถูกต้อง"
        )

    # อ่านชื่อโมเดลที่เลือก
    selected_model_name = str(
        fc_row[selected_model_col]
    ).strip()

    # ตรวจสอบว่าโมเดลที่ระบุมีอยู่ในผลการประเมินหรือไม่
    available_models = [
        model["Model"] for model in models_list
    ]

    if (
        not selected_model_name
        or selected_model_name.lower() == "nan"
        or selected_model_name not in available_models
    ):
        selected_model_name = best_model["Model"]

    # คำนวณเปอร์เซ็นต์การเปลี่ยนแปลง
    next_day_pct = safe_percent(
        next_day_price,
        forecast_latest_close
    )

    next_day_date_label = (
        f"Next trading day (after {base_dt_str})"
    )

    # เตรียมข้อมูลสำหรับกราฟพยากรณ์
    forecast_data = {
        "labels": [
            f"Latest Close ({base_dt_str})",
            f"Next Trading Day ({selected_model_name})"
        ],
        "series": [
            {
                "name": "Latest Close",
                "values": [
                    forecast_latest_close,
                    None
                ]
            },
            {
                "name": f"Predicted Close ({selected_model_name})",
                "values": [
                    None,
                    next_day_price
                ]
            }
        ]
    }

    # =====================================================
    # 6. BACKTEST PREDICTIONS
    # =====================================================

    test_date_col = find_col(
        test_df,
        ["Date"]
    )

    actual_col = find_col(
        test_df,
        ["Actual_Price"]
    )

    # ระบุชื่อโมเดลที่ต้องการอย่างชัดเจน
    prediction_names = [
        "Linear Regression",
        "Random Forest",
        "Gradient Boosting"
    ]

    model_prediction_cols = []

    for model_name in prediction_names:
        try:
            col = find_col(test_df, [model_name])
            model_prediction_cols.append(col)
        except ValueError:
            # ข้ามโมเดลที่ไม่มีคอลัมน์ในไฟล์
            continue

    test_df[test_date_col] = pd.to_datetime(
        test_df[test_date_col],
        errors="coerce"
    )

    test_df[actual_col] = pd.to_numeric(
        test_df[actual_col],
        errors="coerce"
    )

    for col in model_prediction_cols:
        test_df[col] = pd.to_numeric(
            test_df[col],
            errors="coerce"
        )

    test_df = (
        test_df
        .dropna(subset=[test_date_col, actual_col])
        .sort_values(test_date_col)
        .reset_index(drop=True)
    )

    if test_df.empty:
        raise ValueError(
            "ไม่พบข้อมูล Actual Price ที่ใช้สำหรับ Backtest"
        )

    if not model_prediction_cols:
        raise ValueError(
            "ไม่พบคอลัมน์ผลการพยากรณ์ของโมเดลใน test_predictions.csv"
        )

    t_dates = test_df[test_date_col]

    test_period = (
        f"{t_dates.min().year} – {t_dates.max().year}"
    )

    t_labels = t_dates.dt.strftime(
        "%Y-%m-%d"
    ).tolist()

    backtest_columns = [actual_col] + model_prediction_cols

    backtest_series = []

    for col in backtest_columns:
        backtest_series.append({
            "name": (
                "Actual Price"
                if col == actual_col
                else str(col)
            ),
            "values": clean_numeric_list(test_df[col])
        })

    backtest_data = {
        "labels": t_labels,
        "series": backtest_series
    }

    # =====================================================
    # 7. BUILD DASHBOARD PAYLOAD
    # =====================================================

    payload = {
        "kpi": {
            "latest_price": safe_float(latest_price),
            "latest_date": format_date(latest_date),

            "daily_pct": daily_pct,
            "yoy_pct": yoy_pct,

            "next_day_price": next_day_price,
            "next_day_date": next_day_date_label,
            "next_day_pct": next_day_pct,

            "selected_model": selected_model_name,

            "max_5y_price": max_5y_price,
            "min_5y_price": min_5y_price,

            "max_5y_date": max_5y_date,
            "min_5y_date": min_5y_date,

            "latest_monthly_avg": latest_monthly_avg,
            "latest_month_label": latest_month_label,

            "test_period": test_period,

            "best_model": best_model["Model"],
            "best_mae": best_model["MAE"],
            "best_r2": best_model["R2"]
        },

        "history": history_list,
        "monthly": monthly_list,
        "models": models_list,
        "backtest": backtest_data,
        "forecast": forecast_data
    }

    # ตรวจสอบ NaN และ Infinity ก่อนส่งข้อมูลไป JavaScript
    return json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False
    )


# =========================================================
# 8. LOAD HTML DASHBOARD
# =========================================================

try:

    if not HTML_PATH.exists():
        raise FileNotFoundError(
            f"ไม่พบไฟล์ HTML: {HTML_PATH}"
        )

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"ไม่พบโฟลเดอร์ข้อมูล: {DATA_DIR}"
        )

    with open(
        HTML_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        html_template = file.read()

    if "__DATA_JSON__" not in html_template:
        raise ValueError(
            "ไม่พบตำแหน่ง __DATA_JSON__ ในไฟล์ HTML"
        )

    dashboard_data = prepare_dashboard_json()

    final_html = html_template.replace(
        "__DATA_JSON__",
        dashboard_data
    )

    components.html(
        final_html,
        height=1040,
        scrolling=True
    )

except Exception as error:

    st.error(
        "ไม่สามารถโหลด Dashboard ได้"
    )

    st.exception(error)