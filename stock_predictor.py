"""
Stage 1 MVP - Indian Stock Market Price Prediction
====================================================
Markets covered : NSE (National Stock Exchange) via Yahoo Finance
Default stocks  : ^NSEI (Nifty 50), RELIANCE.NS, TCS.NS, INFY.NS

Yahoo Finance ticker format for Indian stocks:
  NSE stocks  → add .NS  (e.g. RELIANCE.NS, HDFCBANK.NS, WIPRO.NS)
  BSE stocks  → add .BO  (e.g. RELIANCE.BO)
  Nifty 50    → ^NSEI
  Sensex      → ^BSESN

Libraries used:
  yfinance   : free stock data from Yahoo Finance
  pandas     : tabular data handling
  numpy      : math and arrays
  sklearn    : Linear Regression + metrics
  matplotlib : charts
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────────────────────────────────────
# SETTINGS — change TICKER to try different stocks
# ─────────────────────────────────────────────────────────────────────────────

TICKER     = "RELIANCE.NS"   # Change this to any NSE stock (see cheat sheet below)
START_DATE = "2022-01-01"
END_DATE   = "2026-06-06"
CURRENCY   = "₹"             # Indian Rupee symbol for chart labels

# ── NSE Ticker Cheat Sheet ────────────────────────────────────────────────────
# Index       : ^NSEI  (Nifty 50),  ^BSESN (Sensex)
# IT Sector   : TCS.NS, INFY.NS, WIPRO.NS, HCLTECH.NS, TECHM.NS
# Banking     : HDFCBANK.NS, ICICIBANK.NS, SBIN.NS, KOTAKBANK.NS, AXISBANK.NS
# Energy      : RELIANCE.NS, ONGC.NS, POWERGRID.NS, NTPC.NS
# Auto        : TATAMOTORS.NS, MARUTI.NS, BAJAJ-AUTO.NS, HEROMOTOCO.NS
# FMCG        : HINDUNILVR.NS, ITC.NS, NESTLEIND.NS
# Pharma      : SUNPHARMA.NS, DRREDDY.NS, CIPLA.NS
# Conglomerate: ADANIENT.NS, ADANIPORTS.NS, LTIM.NS
# ─────────────────────────────────────────────────────────────────────────────


# ── Step 1: Download NSE data ─────────────────────────────────────────────────

print(f"\n📥 Downloading NSE data for {TICKER}...")
print("   (Source: Yahoo Finance — free, no API key needed)\n")

df = yf.download(TICKER, start=START_DATE, end=END_DATE, auto_adjust=True, progress=False)

if df.empty:
    print(f"❌ No data found for ticker '{TICKER}'.")
    print("   Make sure the ticker ends in .NS for NSE stocks.")
    print("   Example: RELIANCE.NS, TCS.NS, HDFCBANK.NS")
    exit()

df = df[["Close"]].dropna()
print(f"✅ Got {len(df)} trading days of NSE data.")
print(f"   Date range : {df.index[0].date()} → {df.index[-1].date()}")
print(f"   Price range: {CURRENCY}{float(df['Close'].min()):.2f} — {CURRENCY}{float(df['Close'].max()):.2f}\n")


# ── Step 2: Feature Engineering ──────────────────────────────────────────────
# We create features that describe recent price behaviour.
# The model learns patterns from these to predict the next day's price.

df["Lag_1"]        = df["Close"].shift(1)          # yesterday
df["Lag_2"]        = df["Close"].shift(2)          # 2 days ago
df["Lag_3"]        = df["Close"].shift(3)          # 3 days ago
df["Lag_5"]        = df["Close"].shift(5)          # 1 week ago
df["MA_5"]         = df["Close"].rolling(5).mean() # 5-day moving average
df["MA_10"]        = df["Close"].rolling(10).mean()# 10-day moving average
df["MA_20"]        = df["Close"].rolling(20).mean()# 20-day moving average (more useful for NSE)
df["Daily_Return"] = df["Close"].pct_change()      # daily % change
df["Volatility_5"] = df["Daily_Return"].rolling(5).std() # 5-day rolling volatility

# Drop NaN rows created by lag/rolling operations
df.dropna(inplace=True)

feature_columns = [
    "Lag_1", "Lag_2", "Lag_3", "Lag_5",
    "MA_5", "MA_10", "MA_20",
    "Daily_Return", "Volatility_5"
]

X = df[feature_columns].values
y = df["Close"].values.ravel()

print(f"🔧 Features created ({len(feature_columns)} total):")
for f in feature_columns:
    print(f"   - {f}")
print()


# ── Step 3: Train/Test Split (time-ordered, no shuffling!) ───────────────────
# NSE follows a 5-day trading week (Mon–Fri), ~250 trading days/year.
# We use the last 20% of data as the test set (about 4–5 months).

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False  # shuffle=False is critical for time-series!
)

split_date = df.index[len(X_train)].date()
print(f"📊 Train : {len(X_train)} days  (up to {split_date})")
print(f"📊 Test  : {len(X_test)} days   (after {split_date})\n")


# ── Step 4: Scale features ────────────────────────────────────────────────────
# Prices in INR can be in thousands (e.g. Reliance ~₹2500), so scaling is important.
# Fit scaler ONLY on training data to avoid data leakage.

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)


# ── Step 5: Train Linear Regression model ─────────────────────────────────────

model = LinearRegression()
model.fit(X_train_scaled, y_train)
print("🤖 Model trained!\n")


# ── Step 6: Predict and Evaluate ─────────────────────────────────────────────

y_pred = model.predict(X_test_scaled)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

avg_price = np.mean(y_test)

print("=" * 50)
print(f"     MODEL PERFORMANCE — {TICKER}")
print("=" * 50)
print(f"  MAE  (Mean Absolute Error)  : {CURRENCY}{mae:.2f}")
print(f"  RMSE (Root Mean Sq Error)   : {CURRENCY}{rmse:.2f}")
print(f"  MAPE (Mean Abs % Error)     : {mape:.2f}%")
print(f"  R²   (Coefficient of Det.)  : {r2:.4f}")
print(f"  Avg test price              : {CURRENCY}{avg_price:.2f}")
print("=" * 50)
print()
print("📌 Plain English:")
print(f"   • The model is off by ~{CURRENCY}{mae:.0f} on average")
print(f"   • That's roughly {mape:.1f}% of the actual price")
print(f"   • R² = {r2:.2f} means the model explains {r2*100:.0f}% of price movement")
print()

# Feature importances
print("🔍 Feature importance (by coefficient magnitude):")
for name, coef in sorted(zip(feature_columns, model.coef_), key=lambda x: abs(x[1]), reverse=True):
    bar = "█" * int(abs(coef) / max(abs(model.coef_)) * 20)
    print(f"   {name:<18} {bar:<20} {coef:+.4f}")
print()


# ── Step 7: Plot results ──────────────────────────────────────────────────────

test_dates = df.index[-len(y_test):]

fig, axes = plt.subplots(3, 1, figsize=(14, 12))
fig.suptitle(
    f"NSE Stock Prediction — {TICKER}  |  Linear Regression Baseline",
    fontsize=13, fontweight="bold", y=0.99
)

# ── Chart 1: Full price history + train/test split ──
ax0 = axes[0]
train_dates = df.index[:len(X_train)]
ax0.plot(train_dates, y_train, color="#4e79a7", linewidth=1.2, label="Training data")
ax0.plot(test_dates, y_test,   color="#59a14f", linewidth=1.5, label="Actual (test period)")
ax0.plot(test_dates, y_pred,   color="#f28e2b", linewidth=1.5, linestyle="--", label="Predicted (test period)")
ax0.axvline(x=df.index[len(X_train)], color="gray", linestyle=":", linewidth=1.2, label="Train/Test split")
ax0.set_title("Full Price History with Train/Test Split")
ax0.set_ylabel(f"Close Price ({CURRENCY})")
ax0.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"₹{x:,.0f}"))
ax0.legend(fontsize=9)
ax0.grid(True, alpha=0.25)

# ── Chart 2: Actual vs Predicted (test period zoomed in) ──
ax1 = axes[1]
ax1.plot(test_dates, y_test, label="Actual",    color="#59a14f", linewidth=2)
ax1.plot(test_dates, y_pred, label="Predicted", color="#f28e2b", linewidth=1.5, linestyle="--")
ax1.fill_between(test_dates, y_test, y_pred, alpha=0.15, color="#e15759")
ax1.set_title("Actual vs Predicted — Test Period (zoomed in)")
ax1.set_ylabel(f"Close Price ({CURRENCY})")
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"₹{x:,.0f}"))
ax1.legend()
ax1.grid(True, alpha=0.25)
ax1.annotate(
    f"MAPE: {mape:.2f}%   R²: {r2:.3f}   MAE: {CURRENCY}{mae:.0f}",
    xy=(0.02, 0.93), xycoords="axes fraction", fontsize=9,
    bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8)
)

# ── Chart 3: Error distribution ──
ax2 = axes[2]
errors = y_pred - y_test
colors = ["#d62728" if e < 0 else "#2ca02c" for e in errors]
ax2.bar(test_dates, errors, color=colors, alpha=0.7, width=1)
ax2.axhline(0,    color="black",  linewidth=0.8)
ax2.axhline(mae,  color="#f28e2b", linewidth=1.2, linestyle="--", label=f"+MAE ({CURRENCY}{mae:.0f})")
ax2.axhline(-mae, color="#f28e2b", linewidth=1.2, linestyle="--", label=f"-MAE ({CURRENCY}{mae:.0f})")
ax2.set_title("Daily Prediction Error (Predicted − Actual)")
ax2.set_ylabel(f"Error ({CURRENCY})")
ax2.set_xlabel("Date")
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"₹{x:,.0f}"))
ax2.legend()
ax2.grid(True, alpha=0.25)

plt.tight_layout()
output_filename = f"nse_prediction_{TICKER.replace('.NS','').replace('^','')}_stage1.png"
plt.savefig(output_filename, dpi=150, bbox_inches="tight")
print(f"📈 Chart saved as '{output_filename}'")
plt.show()


# ── Step 8: Next trading day prediction ──────────────────────────────────────

print("\n" + "=" * 50)
print(f"     NEXT TRADING DAY PREDICTION — {TICKER}")
print("=" * 50)

next_features = np.array([[
    float(df["Close"].iloc[-1]),
    float(df["Close"].iloc[-2]),
    float(df["Close"].iloc[-3]),
    float(df["Close"].iloc[-5]),
    float(df["MA_5"].iloc[-1]),
    float(df["MA_10"].iloc[-1]),
    float(df["MA_20"].iloc[-1]),
    float(df["Daily_Return"].iloc[-1]),
    float(df["Volatility_5"].iloc[-1]),
]])

next_scaled     = scaler.transform(next_features)
next_prediction = model.predict(next_scaled)[0]
last_price      = float(df["Close"].iloc[-1])
change          = next_prediction - last_price
change_pct      = (change / last_price) * 100

print(f"  Last closing price  : {CURRENCY}{last_price:,.2f}")
print(f"  Predicted next day  : {CURRENCY}{next_prediction:,.2f}")
print(f"  Expected change     : {'+' if change >= 0 else ''}{CURRENCY}{change:.2f} ({change_pct:+.2f}%)")
print()

# ── Run all 4 default stocks at once ────────────────────────────────────────
print("=" * 50)
print("  QUICK SCAN — Nifty 50 + Top Stocks")
print("=" * 50)

watchlist = {
    "^NSEI"        : "Nifty 50 Index",
    "RELIANCE.NS"  : "Reliance Industries",
    "TCS.NS"       : "Tata Consultancy Services",
    "INFY.NS"      : "Infosys",
    "HDFCBANK.NS"  : "HDFC Bank",
    "ICICIBANK.NS" : "ICICI Bank",
}

print(f"  {'Ticker':<16} {'Company':<28} {'Last Price':>12} {'Pred. Next':>12} {'Change':>10}")
print("  " + "-" * 82)

for tkr, name in watchlist.items():
    try:
        tmp = yf.download(tkr, start=START_DATE, end=END_DATE,
                          auto_adjust=True, progress=False)
        if tmp.empty or len(tmp) < 25:
            raise ValueError("insufficient data")

        tmp = tmp[["Close"]].dropna()
        tmp["Lag_1"]        = tmp["Close"].shift(1)
        tmp["Lag_2"]        = tmp["Close"].shift(2)
        tmp["Lag_3"]        = tmp["Close"].shift(3)
        tmp["Lag_5"]        = tmp["Close"].shift(5)
        tmp["MA_5"]         = tmp["Close"].rolling(5).mean()
        tmp["MA_10"]        = tmp["Close"].rolling(10).mean()
        tmp["MA_20"]        = tmp["Close"].rolling(20).mean()
        tmp["Daily_Return"] = tmp["Close"].pct_change()
        tmp["Volatility_5"] = tmp["Daily_Return"].rolling(5).std()
        tmp.dropna(inplace=True)

        Xt = tmp[feature_columns].values
        yt = tmp["Close"].values.ravel()
        Xtr, Xte, ytr, yte = train_test_split(Xt, yt, test_size=0.2, shuffle=False)
        sc  = StandardScaler()
        Xtr = sc.fit_transform(Xtr)
        Xte = sc.transform(Xte)
        m   = LinearRegression().fit(Xtr, ytr)

        nf = np.array([[
            float(tmp["Close"].iloc[-1]),
            float(tmp["Close"].iloc[-2]),
            float(tmp["Close"].iloc[-3]),
            float(tmp["Close"].iloc[-5]),
            float(tmp["MA_5"].iloc[-1]),
            float(tmp["MA_10"].iloc[-1]),
            float(tmp["MA_20"].iloc[-1]),
            float(tmp["Daily_Return"].iloc[-1]),
            float(tmp["Volatility_5"].iloc[-1]),
        ]])
        pred   = m.predict(sc.transform(nf))[0]
        last_p = float(tmp["Close"].iloc[-1])
        chg    = pred - last_p
        chg_p  = (chg / last_p) * 100
        arrow  = "▲" if chg >= 0 else "▼"
        print(f"  {tkr:<16} {name:<28} {CURRENCY}{last_p:>10,.2f} {CURRENCY}{pred:>10,.2f} {arrow}{abs(chg_p):>7.2f}%")
    except Exception:
        print(f"  {tkr:<16} {name:<28} {'—':>12} {'—':>12} {'error':>10}")

print()
print("⚠️  DISCLAIMER: Educational project only. Not SEBI-registered investment advice.")
print("   NSE/BSE trading involves significant risk. Do not trade based on this model.\n")