# import streamlit as st
# st.title('Stock App Running Successfully')




import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.express as px
from prophet import Prophet
from pmdarima import auto_arima
from sklearn.metrics import mean_absolute_error
import numpy as np

st.set_page_config(page_title="Stock Forecast App", layout="wide")

st.title("📈 Ultimate Stock Forecast Dashboard")

# ---------------- INPUT ----------------
stock = st.text_input("Enter Stock Symbol", "AAPL")

# ---------------- LOAD DATA ----------------
df = yf.download(stock, start="2018-01-01", end="2024-01-01")

# 🔥 FIX 1: MultiIndex column issue
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

df = df[['Close']].dropna()

# 🔥 FIX 2: Frequency + fill
df = df.asfreq('B')
df = df.ffill()

# ---------------- ACTUAL GRAPH ----------------
st.subheader("📊 Actual Stock Price")
fig = px.line(df, y="Close", title=f"{stock} Price")
st.plotly_chart(fig, use_container_width=True)

# ---------------- TRAIN TEST ----------------
train_size = int(len(df)*0.8)
train, test = df[:train_size], df[train_size:]

# ---------------- AUTO ARIMA ----------------
st.write("Training Auto ARIMA...")
model_arima = auto_arima(
    train['Close'],
    seasonal=False,
    suppress_warnings=True
)

forecast_arima = model_arima.predict(n_periods=len(test))

# 🔥 FIX 3: Index alignment
forecast_arima = pd.Series(forecast_arima, index=test.index)

# ---------------- PROPHET ----------------
st.write("Training Prophet...")
prophet_df = df.reset_index()
prophet_df.columns = ['ds','y']

model_p = Prophet(
    daily_seasonality=True,
    yearly_seasonality=True
)

model_p.fit(prophet_df[:train_size])

future = model_p.make_future_dataframe(periods=len(test), freq='B')
forecast_p = model_p.predict(future)

forecast_prophet = forecast_p[['ds','yhat']].tail(len(test))
forecast_prophet.set_index('ds', inplace=True)

# 🔥 FIX 4: Align prophet index with test
forecast_prophet = forecast_prophet.reindex(test.index)

# ---------------- METRICS ----------------
mae_arima = mean_absolute_error(test['Close'], forecast_arima)
mae_prophet = mean_absolute_error(test['Close'], forecast_prophet['yhat'])

st.subheader("📉 Model Performance")
st.write(f"ARIMA MAE: {round(mae_arima,2)}")
st.write(f"Prophet MAE: {round(mae_prophet,2)}")

# ---------------- COMPARISON GRAPH ----------------
st.subheader("📊 Prediction Comparison")

compare_df = pd.DataFrame({
    "Actual": test['Close'],
    "ARIMA": forecast_arima,
    "Prophet": forecast_prophet['yhat']
})

# 🔥 FIX 5: Plotly graph (better than st.line_chart)
fig2 = px.line(compare_df, title="Model Comparison")
st.plotly_chart(fig2, use_container_width=True)

# ---------------- INSIGHT ----------------
st.subheader("💡 Insight")
if mae_prophet < mae_arima:
    st.success("Prophet performed better than ARIMA")
else:
    st.warning("ARIMA performed better than Prophet")