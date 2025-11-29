# app.py
# Run: streamlit run app.py

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from model_core import run_pipeline

st.set_page_config(page_title="Fractional-Diff Stock Forecaster", layout="wide")
st.title("Fractional-Diff + Neural Network — Stock Forecast Prototype")
st.markdown("Upload CSV (Date,Open,High,Low,Close,Volume) **or** enter a ticker to fetch data from Yahoo Finance.")

col1, col2 = st.columns([2,1])

with col1:
    uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
    ticker = st.text_input("Or enter ticker (e.g. AAPL)", value="AAPL")
    start_date = st.date_input("Start date", value=pd.to_datetime("2015-01-01"))
    end_date = st.date_input("End date (leave default for today)", value=pd.to_datetime(pd.Timestamp.today().date()))

with col2:
    st.write("Model parameters")
    d = st.slider("Fractional order d", 0.0, 0.9, 0.4, step=0.05)
    lookback = st.slider("Lookback (timesteps)", 10, 90, 30, step=5)
    epochs = st.slider("Training epochs", 5, 60, 20, step=5)
    run_button = st.button("Train & Run Model")

if run_button:
    st.info("Starting pipeline — this may take a few minutes.")
    try:
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file, parse_dates=['Date'])
            df.to_csv("data/temp_uploaded.csv", index=False)
            results = run_pipeline(csv_path="data/temp_uploaded.csv", d=float(d), lookback=int(lookback), epochs=int(epochs), save_model=True, model_name=f"models/uploaded_d{d}.h5")
        else:
            results = run_pipeline(ticker=ticker, d=float(d), lookback=int(lookback), epochs=int(epochs), save_model=True)
        st.success("Done — model trained and predictions generated.")

        st.subheader("Metrics")
        st.write(f"MSE: {results['mse']:.4f}")
        st.write(f"MAPE: {results['mape']:.4f}")

        st.subheader("Predicted vs True (Test Period)")
        fig, ax = plt.subplots(figsize=(10,4))
        ax.plot(results['test_dates'], results['true_prices'], label='True Price')
        ax.plot(results['test_dates'], results['predicted_prices'], label='Predicted Price')
        ax.set_xticks(results['test_dates'][::max(1, len(results['test_dates'])//8)])
        ax.tick_params(axis='x', rotation=30)
        ax.legend(); ax.set_xlabel("Date"); ax.set_ylabel("Price")
        st.pyplot(fig)

        pred_df = pd.DataFrame({
            "date": results['test_dates'],
            "true_price": results['true_prices'],
            "predicted_price": results['predicted_prices']
        })
        csv_bytes = pred_df.to_csv(index=False).encode()
        st.download_button("Download Predictions CSV", data=csv_bytes, file_name="predictions.csv", mime="text/csv")
    except Exception as e:
        st.error(f"Error: {e}")
