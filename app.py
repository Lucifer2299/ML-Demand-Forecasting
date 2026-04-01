import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(page_title="Demand Forecasting", layout="wide")

st.title("📊 Smart Supply Chain Demand Forecasting System")
st.markdown("Predict future demand with AI-powered insights")

# -------------------------------
# LOAD MODEL
# -------------------------------
try:
    model = joblib.load("model1.0.pkl")
except:
    st.error("❌ model.pkl not found. Train model first.")
    st.stop()

# -------------------------------
# SIDEBAR
# -------------------------------
st.sidebar.header("⚙️ Controls")

uploaded_file = st.sidebar.file_uploader("Upload Dataset", type=["csv"])
store = st.sidebar.number_input("Store ID", value=1)
dept = st.sidebar.number_input("Department ID", value=1)
horizon = st.sidebar.selectbox("Forecast Horizon", [1, 2, 3, 4])

# -------------------------------
# MAIN
# -------------------------------
if uploaded_file:

    df = pd.read_csv(uploaded_file)

    # 🔍 Show columns
    st.sidebar.write("Columns:", df.columns.tolist())

    # -------------------------------
    # FIX COLUMN MAPPING
    # -------------------------------
    if 'Weekly_Sales' not in df.columns:
        if 'Total Amount' in df.columns:
            df['Weekly_Sales'] = df['Total Amount']
        elif 'Sales' in df.columns:
            df['Weekly_Sales'] = df['Sales']
        else:
            st.error("Dataset must contain Weekly_Sales / Sales / Total Amount")
            st.stop()

    if 'Date' not in df.columns:
        st.error("Dataset must contain Date column")
        st.stop()

    if 'Store' not in df.columns:
        df['Store'] = 1
    if 'Dept' not in df.columns:
        df['Dept'] = 1

    # -------------------------------
    # PREPROCESS
    # -------------------------------
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values(by='Date')

    df = df[(df['Store'] == store) & (df['Dept'] == dept)]

    if len(df) < 10:
        st.warning("Not enough data")
        st.stop()

    # -------------------------------
    # FEATURE ENGINEERING (IMPROVED)
    # -------------------------------
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Week'] = df['Date'].dt.isocalendar().week.astype(int)

    df['lag_1'] = df['Weekly_Sales'].shift(1)
    df['lag_2'] = df['Weekly_Sales'].shift(2)
    df['lag_3'] = df['Weekly_Sales'].shift(3)
    df['lag_4'] = df['Weekly_Sales'].shift(4)
    df['lag_5'] = df['Weekly_Sales'].shift(5)
    df['lag_6'] = df['Weekly_Sales'].shift(6)

    df['rolling_mean_4'] = df['Weekly_Sales'].rolling(4).mean()
    df['rolling_std_4'] = df['Weekly_Sales'].rolling(4).std()

    df = df.dropna().reset_index(drop=True)

    # -------------------------------
    # FORECAST BUTTON
    # -------------------------------
    if st.sidebar.button("🚀 Generate Forecast"):

        predictions = []
        last_data = df.copy()

        for i in range(horizon):

            last_row = last_data.iloc[-1:].copy()

            # Shift lags
            last_row['lag_6'] = last_row['lag_5']
            last_row['lag_5'] = last_row['lag_4']
            last_row['lag_4'] = last_row['lag_3']
            last_row['lag_3'] = last_row['lag_2']
            last_row['lag_2'] = last_row['lag_1']
            last_row['lag_1'] = last_row['Weekly_Sales']

            last_row['Date'] += pd.Timedelta(weeks=1)

            last_row['Year'] = last_row['Date'].dt.year
            last_row['Month'] = last_row['Date'].dt.month
            last_row['Week'] = last_row['Date'].dt.isocalendar().week.astype(int)

            X_future = last_row.drop(['Weekly_Sales', 'Date'], axis=1)

            pred = model.predict(X_future)[0]

            # 🔥 SMOOTHING (IMPORTANT FIX)
            prev = last_row['Weekly_Sales'].values[0]
            pred = 0.7 * pred + 0.3 * prev

            last_row['Weekly_Sales'] = pred
            last_data = pd.concat([last_data, last_row])

            predictions.append(pred)

        # -------------------------------
        # KPI
        # -------------------------------
        st.subheader("📌 Key Metrics")

        col1, col2, col3 = st.columns(3)

        avg_pred = np.mean(predictions)
        last_val = df['Weekly_Sales'].iloc[-1]
        change = ((avg_pred - last_val) / last_val) * 100

        col1.metric("Last Week", round(last_val, 2))
        col2.metric("Avg Forecast", round(avg_pred, 2))
        col3.metric("Change %", f"{round(change,2)}%")

        # -------------------------------
        # RESULTS
        # -------------------------------
        st.subheader("📈 Forecast")

        for i, val in enumerate(predictions, 1):
            st.write(f"Week {i}: {round(val,2)}")

        # -------------------------------
        # ALERTS
        # -------------------------------
        st.subheader("🚨 Alerts")

        if change > 20:
            st.error("High demand spike! Increase stock.")
        elif change < -20:
            st.warning("Demand drop expected.")
        else:
            st.success("Stable demand")

        # -------------------------------
        # CONFIDENCE
        # -------------------------------
        st.subheader("📊 Confidence")

        if np.std(predictions) < 0.1 * avg_pred:
            st.success("High Confidence")
        elif np.std(predictions) < 0.3 * avg_pred:
            st.warning("Moderate Confidence")
        else:
            st.error("Low Confidence")

        # -------------------------------
        # GRAPH (FIXED)
        # -------------------------------
        st.subheader("📉 Visualization")

        fig, ax = plt.subplots(figsize=(10,5))

        # Past
        ax.plot(range(len(df)), df['Weekly_Sales'], label="Past")

        # Forecast (continuous)
        forecast_x = list(range(len(df)-1, len(df)+horizon))
        forecast_y = [df['Weekly_Sales'].iloc[-1]] + predictions

        ax.plot(forecast_x, forecast_y, label="Forecast")

        ax.legend()
        ax.set_title("Demand Forecast")

        st.pyplot(fig)

else:
    st.info("⬅️ Upload dataset to begin")