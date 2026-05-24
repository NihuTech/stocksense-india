# ============================================================
# STOCK MARKET ANALYSIS PROJECT
# Stocks: Reliance, TCS, HDFC Bank, Tata Motors, ITC
# ============================================================

import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# --- Step 1: Define our 5 stocks ---
# .NS means NSE (National Stock Exchange, India)
stocks = {
    'Reliance': 'RELIANCE.NS',
    'TCS':      'TCS.NS',
    'HDFC Bank':'HDFCBANK.NS',
    'Tata Motors': 'TATAMOTORS.NS',
    'ITC':      'ITC.NS'
}

# --- Step 2: Download 2 years of historical data ---
print("Downloading stock data... please wait")

data = {}  # empty dictionary to store each stock's data

for name, ticker in stocks.items():
    data[name] = yf.download(ticker, start='2022-01-01', end='2024-01-01', progress=False)
    print(f"  {name}: {len(data[name])} days of data downloaded")

print("\nDone! Let's look at Reliance data:")
print(data['Reliance'].tail())  # show last 5 rows
# ============================================================
# PHASE 2 — PRICE CHARTS + MOVING AVERAGES
# ============================================================

# Fix Tata Motors ticker
stocks['Tata Motors'] = 'TATAMOTORS.BO'  # use BSE instead
data['Tata Motors'] = yf.download('TATAMOTORS.BO', start='2022-01-01', end='2024-01-01', progress=False)
print(f"Tata Motors (fixed): {len(data['Tata Motors'])} days downloaded")

# --- Plot closing prices of all 5 stocks ---
plt.figure(figsize=(14, 6))

for name in stocks:
    if len(data[name]) > 0:
        # normalize to 100 so all stocks start at same point (easy comparison)
        normalized = data[name]['Close'] / data[name]['Close'].iloc[0] * 100
        plt.plot(normalized, label=name)

plt.title('Stock Price Growth (Normalized to 100) — 2022 to 2024')
plt.xlabel('Date')
plt.ylabel('Growth (Base = 100)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('price_chart.png')  # saves as image
plt.show()
print("Chart saved as price_chart.png")

# --- Moving Average for Reliance ---
rel = data['Reliance'].copy()
rel['MA_20'] = rel['Close'].rolling(window=20).mean()   # 20-day average
rel['MA_50'] = rel['Close'].rolling(window=50).mean()   # 50-day average

plt.figure(figsize=(14, 6))
plt.plot(rel['Close'], label='Reliance Price', alpha=0.8)
plt.plot(rel['MA_20'], label='20-Day Moving Avg', linewidth=2)
plt.plot(rel['MA_50'], label='50-Day Moving Avg', linewidth=2)
plt.title('Reliance Industries — Price with Moving Averages')
plt.xlabel('Date')
plt.ylabel('Price (INR)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('reliance_ma.png')
plt.show()
print("Moving average chart saved!")
# ============================================================
# PHASE 3 — RETURNS, VOLATILITY & CORRELATION HEATMAP
# ============================================================

# --- Build a combined closing price dataframe ---
close_prices = pd.DataFrame()

for name in stocks:
    if len(data[name]) > 0:
        close_prices[name] = data[name]['Close'].squeeze()

# --- Daily returns (% change each day) ---
daily_returns = close_prices.pct_change().dropna()

# --- Total return over 2 years ---
print("\n=== TOTAL RETURNS (2022-2024) ===")
total_returns = (close_prices.iloc[-1] / close_prices.iloc[0] - 1) * 100
for stock, ret in total_returns.items():
    print(f"  {stock}: {ret:.1f}%")

# --- Volatility (risk) = std deviation of daily returns ---
print("\n=== VOLATILITY / RISK (lower = safer) ===")
volatility = daily_returns.std() * 100
for stock, vol in volatility.items():
    print(f"  {stock}: {vol:.2f}%")

# --- Correlation Heatmap ---
plt.figure(figsize=(8, 6))
corr = daily_returns.corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, square=True, linewidths=1)
plt.title('Stock Correlation Heatmap\n(1.0 = move together, -1.0 = move opposite)')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.show()
print("\nHeatmap saved!")
# ============================================================
# PHASE 4 — ML PRICE PREDICTION MODEL (Linear Regression)
# ============================================================

print("\n=== BUILDING ML MODEL TO PREDICT RELIANCE PRICE ===")

# --- Create features from Reliance data ---
ml_data = data['Reliance'][['Close']].copy()
ml_data = ml_data.droplevel('Ticker', axis=1) if isinstance(ml_data.columns, pd.MultiIndex) else ml_data

# Features: use past prices to predict next day
ml_data['MA_20']       = ml_data['Close'].rolling(20).mean()
ml_data['MA_50']       = ml_data['Close'].rolling(50).mean()
ml_data['Daily_Return']= ml_data['Close'].pct_change()
ml_data['Volatility']  = ml_data['Daily_Return'].rolling(20).std()
ml_data['Target']      = ml_data['Close'].shift(-1)  # next day's price
ml_data.dropna(inplace=True)

# --- Split into features (X) and target (y) ---
X = ml_data[['Close', 'MA_20', 'MA_50', 'Daily_Return', 'Volatility']]
y = ml_data['Target']

# --- Train/Test split (80% train, 20% test) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False)  # shuffle=False keeps time order

# --- Train the model ---
model = LinearRegression()
model.fit(X_train, y_train)

# --- Test the model ---
predictions = model.predict(X_test)
r2  = r2_score(y_test, predictions)
mse = mean_squared_error(y_test, predictions)

print(f"  R² Score : {r2:.4f}  (1.0 = perfect, 0 = useless)")
print(f"  RMSE     : ₹{np.sqrt(mse):.2f}  (avg prediction error in rupees)")

# --- Plot actual vs predicted ---
plt.figure(figsize=(14, 6))
plt.plot(y_test.values, label='Actual Price', color='blue', alpha=0.8)
plt.plot(predictions,  label='Predicted Price', color='red', linestyle='--')
plt.title('Reliance Price — Actual vs ML Predicted')
plt.xlabel('Days')
plt.ylabel('Price (INR)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('ml_prediction.png')
plt.show()
print("\nML prediction chart saved!")
print("\n✅ PROJECT COMPLETE! All 4 phases done!")
