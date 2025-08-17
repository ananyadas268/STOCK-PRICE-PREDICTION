import os
import io
import base64
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import joblib

app = Flask(__name__)

# Load model and scaler
model = load_model("lstm_model.h5")
scaler = joblib.load("scaler.save")

@app.route("/", methods=["GET", "POST"])
def index():
    predicted_price = None
    ticker = None
    plot_url = None
    stats = {}

    if request.method == "POST":
        ticker = request.form["ticker"].upper()
        try:
            df = yf.download(ticker, start='2015-01-01', end='2023-12-31')
            if df.empty:
                return render_template("index.html", error="Invalid or delisted ticker symbol.", ticker=ticker)

            # Extract required data
            close_data = df[["Close"]].copy()
            last_60_days = close_data[-60:].values
            scaled_data = scaler.transform(last_60_days)
            X_test = np.reshape(scaled_data, (1, scaled_data.shape[0], scaled_data.shape[1]))
            predicted_price = model.predict(X_test)[0][0]
            predicted_price = scaler.inverse_transform([[predicted_price]])[0][0]

            # Stats for UI
            stats = {
                "latest_close": round(close_data["Close"].iloc[-1], 2),
                "mean_30": round(close_data["Close"].tail(30).mean(), 2),
                "min_30": round(close_data["Close"].tail(30).min(), 2),
                "max_30": round(close_data["Close"].tail(30).max(), 2),
                "volume_avg": round(df["Volume"].tail(30).mean(), 2)
            }

            # Plotting past + predicted
            close_prices = df['Close'].tail(60).tolist()
            full_series = close_prices + [predicted_price]
            days = list(range(len(full_series)))

            plt.figure(figsize=(10, 5))
            plt.plot(days[:-1], close_prices, label="Past Prices")
            plt.plot(days[-2:], full_series[-2:], label="Prediction", color='red', marker='o', linestyle='--')
            plt.title(f"{ticker} - Past 60 Days + Predicted Price")
            plt.xlabel("Days")
            plt.ylabel("Price")
            plt.legend()
            plt.tight_layout()

            # Save plot to base64 string
            buf = io.BytesIO()
            plt.savefig(buf, format="png")
            buf.seek(0)
            plot_url = base64.b64encode(buf.read()).decode("utf-8")
            buf.close()
            plt.close()

        except Exception as e:
            return render_template("index.html", error=f"Error: {str(e)}", ticker=ticker)

    return render_template("index.html",
                           predicted_price=round(predicted_price, 2) if predicted_price else None,
                           ticker=ticker,
                           plot_url=f"data:image/png;base64,{plot_url}" if plot_url else None,
                           stats=stats)

if __name__ == "__main__":
    app.run(debug=True)
