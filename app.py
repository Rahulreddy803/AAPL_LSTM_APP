import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.graph_objects as go
import yfinance as yf
from datetime import timedelta
from tensorflow.keras.models import load_model
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="AAPL LSTM Forecast App", layout="wide")

# -------------------------------
# Sidebar Inputs
# -------------------------------
st.sidebar.header("Upload Model Files")

model_file = st.sidebar.file_uploader("Upload lstm_model.h5", type=["h5"])
scaler_file = st.sidebar.file_uploader("Upload scaler.pkl", type=["pkl"])
meta_file = st.sidebar.file_uploader("Upload model_meta.json", type=["json"])

st.sidebar.write("---")
st.sidebar.header("Upload Dataset")
csv_file = st.sidebar.file_uploader("Upload AAPL.csv", type=["csv"])
use_yf = st.sidebar.checkbox("Use Yahoo Finance instead", value=True)
ticker = st.sidebar.text_input("Ticker", value="AAPL")

forecast_days = st.sidebar.number_input("Forecast Days", min_value=1, max_value=200, value=30)
look_back_override = st.sidebar.number_input("LOOK_BACK override (if metadata missing)", min_value=1, max_value=300, value=60)

# -------------------------------
# Load model, scaler, metadata
# -------------------------------
def load_model_files():
    model = None
    scaler = None
    meta = None

    # --- MODEL ---
    if model_file is not None:
        with open("uploaded_model.h5", "wb") as f:
            f.write(model_file.read())
        try:
            model = load_model("uploaded_model.h5")
        except Exception as e:
            st.error(f"❌ Failed to load uploaded model: {e}")
            return None, None, None
    else:
        try:
            model = load_model("model/lstm_model.h5")
        except:
            st.error("❌ Model not found. Upload lstm_model.h5")
            return None, None, None

    # --- SCALER ---
    if scaler_file is not None:
        with open("uploaded_scaler.pkl", "wb") as f:
            f.write(scaler_file.read())
        try:
            scaler = joblib.load("uploaded_scaler.pkl")
        except Exception as e:
            st.error(f"❌ Failed to load uploaded scaler: {e}")
            return None, None, None
    else:
        try:
            scaler = joblib.load("model/scaler.pkl")
        except:
            st.error("❌ Scaler not found. Upload scaler.pkl")
            return None, None, None

    # --- META ---
    if meta_file is not None:
        try:
            meta = json.load(meta_file)
        except Exception as e:
            st.error(f"❌ Failed to load metadata: {e}")
            return None, None, None
    else:
        try:
            with open("model/model_meta.json", "r") as f:
                meta = json.load(f)
        except:
            st.warning("⚠️ No metadata found. Using LOOK_BACK override.")
            meta = {"look_back": look_back_override}

    return model, scaler, meta

model, scaler, meta = load_model_files()

# Validate model load
if model is None or scaler is None or meta is None:
    st.error("❌ Model files not loaded correctly. Please upload all required files.")
    st.stop()

look_back = meta.get("look_back", look_back_override)

# -------------------------------
# Load Dataset Function
# -------------------------------
def load_dataset():
    # Uploaded CSV
    if csv_file is not None:
        df = pd.read_csv(csv_file)
        df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
        return df

    # Yahoo Finance
    if use_yf:
        df = yf.download(ticker, period="5y")
        df = df.reset_index()
        df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
        return df

    # Local fallback
    try:
        df = pd.read_csv("data/AAPL.csv")
        df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
        return df
    except:
        st.error("❌ No CSV found. Upload AAPL.csv or enable Yahoo Finance.")
        return None

df = load_dataset()
if df is None:
    st.stop()

df = df[['Date', 'Close']]
df = df.sort_values("Date")

st.subheader("📘 AAPL Historical Data (Last 10 rows)")
st.dataframe(df.tail(10))

# -------------------------------
# Forecast Function
# -------------------------------
def make_forecast(model, scaler, data, horizon, look_back):
    values = data['Close'].values.reshape(-1,1)
    scaled_vals = scaler.transform(values)

    last_window = scaled_vals[-look_back:].reshape(look_back)

    preds = []
    window = last_window.copy()

    for _ in range(horizon):
        x = window.reshape(1, look_back, 1)
        yhat = model.predict(x, verbose=0)[0][0]
        preds.append(yhat)
        window = np.append(window[1:], yhat)

    preds = np.array(preds).reshape(-1,1)
    preds = scaler.inverse_transform(preds).flatten()

    dates = [df['Date'].iloc[-1] + timedelta(days=i+1) for i in range(horizon)]
    return pd.DataFrame({'Date': dates, 'Forecast': preds})

# -------------------------------
# Forecast Section
# -------------------------------
st.write("---")
st.header("📈 Forecast Results")

if st.button("Run Forecast"):
    with st.spinner("Running LSTM Forecast..."):
        forecast_df = make_forecast(model, scaler, df, forecast_days, look_back)

        st.success("Forecast completed!")

        st.subheader("🔮 Forecast Preview")
        st.dataframe(forecast_df.head())

        # Plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df['Date'], y=df['Close'], mode='lines', name='Historical'))
        fig.add_trace(go.Scatter(x=forecast_df['Date'], y=forecast_df['Forecast'], mode='lines+markers', name='Forecast'))
        fig.update_layout(title="AAPL Forecast", xaxis_title="Date", yaxis_title="Price", height=600)
        st.plotly_chart(fig, use_container_width=True)

        # Download CSV
        csv_data = forecast_df.to_csv(index=False).encode('utf-8')
        st.download_button("Download Forecast CSV", csv_data, "forecast.csv", mime="text/csv")

st.write("---")
st.caption("AAPL LSTM Forecast App — Powered by Streamlit & TensorFlow")
