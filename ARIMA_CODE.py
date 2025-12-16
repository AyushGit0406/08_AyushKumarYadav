# ===============================
# 📦 Install dependencies
# ===============================

# ===============================
# 📥 Import libraries
# ===============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from pmdarima import auto_arima
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ===============================
# 📊 Enhanced Synthetic Dataset (Strong Trend + Autocorrelation)
# ===============================
np.random.seed(42)
n = 200

# Create a strong upward trend with exponential growth
time = np.arange(n)
trend = 50 + 2.5 * time + 0.015 * (time ** 2)  # Quadratic trend

# Add seasonal pattern
seasonal = 15 * np.sin(2 * np.pi * time / 12)

# Add autocorrelated noise (makes it realistic time series)
noise = np.random.normal(0, 5, n)
for i in range(1, n):
    noise[i] += 0.7 * noise[i-1]  # AR(1) noise component

# Combine all components
series = trend + seasonal + noise

dates = pd.date_range(start='2005-01-01', periods=n, freq='M')
series = pd.Series(series, index=dates, name="Revenue")

print("📊 Dataset Statistics:")
print(f"Mean: {series.mean():.2f}")
print(f"Std: {series.std():.2f}")
print(f"Min: {series.min():.2f}")
print(f"Max: {series.max():.2f}")
print(series.head())

# ===============================
# 📈 Plot Original Time Series
# ===============================
plt.figure(figsize=(14,5))
plt.plot(series, linewidth=2, color='darkblue')
plt.title("Synthetic Revenue Data (Strong Trend + Seasonality)", fontsize=14, fontweight='bold')
plt.xlabel("Year", fontsize=12)
plt.ylabel("Revenue ($1000s)", fontsize=12)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ===============================
# 🔍 Trend, Seasonality, Residual (Decomposition)
# ===============================
decomposition = seasonal_decompose(series, model='additive', period=12)
fig = decomposition.plot()
fig.set_size_inches(14, 8)
plt.suptitle("Time Series Decomposition", fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# ===============================
# 📉 Moving Average
# ===============================
moving_avg = series.rolling(12).mean()
plt.figure(figsize=(14,5))
plt.plot(series, label="Original", alpha=0.7, linewidth=1.5)
plt.plot(moving_avg, label="12-Month Moving Average", linewidth=2.5, color='red')
plt.legend(fontsize=11)
plt.title("Moving Average Smoothing", fontsize=14, fontweight='bold')
plt.xlabel("Year", fontsize=12)
plt.ylabel("Revenue", fontsize=12)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ===============================
# 📊 ACF & PACF
# ===============================
fig, axes = plt.subplots(1, 2, figsize=(14,5))
plot_acf(series, lags=40, ax=axes[0])
axes[0].set_title("ACF - Autocorrelation Function", fontsize=12, fontweight='bold')
plot_pacf(series, lags=40, method="ywm", ax=axes[1])
axes[1].set_title("PACF - Partial Autocorrelation", fontsize=12, fontweight='bold')
plt.tight_layout()
plt.show()

# ===============================
# Train-test split (80-20)
# ===============================
split_point = int(0.8 * len(series))
train, test = series[:split_point], series[split_point:]

print(f"\n📊 Split Info: Train={len(train)} months, Test={len(test)} months")

# ===============================
# 📉 Auto Regression (AR)
# ===============================
print("\n" + "="*60)
print("🔵 AR MODEL - Uses only past values")
print("="*60)
print("Formula: Y_t = c + φ1*Y(t-1) + φ2*Y(t-2) + ... + ε_t")
print("Problem: Cannot handle trend - predictions lag behind actual values")

ar_model = AutoReg(train, lags=5).fit()
ar_pred = ar_model.predict(start=len(train), end=len(series)-1)

ar_mse = mean_squared_error(test, ar_pred)
ar_mae = mean_absolute_error(test, ar_pred)

print(f"\n📊 AR Model Results:")
print(f"   MSE: {ar_mse:.2f}")
print(f"   MAE: {ar_mae:.2f}")
print(f"   First 5 Predictions: {ar_pred[:5].values}")
print(f"   First 5 Actuals:     {test[:5].values}")

plt.figure(figsize=(14,5))
plt.plot(test.index, test.values, label="Actual Future Data", linewidth=2.5, color='green', marker='o', markersize=4)
plt.plot(test.index, ar_pred, label="AR Predictions", linewidth=2, linestyle='--', color='red', marker='s', markersize=3)
plt.title(f"AR Model Prediction (MAE: {ar_mae:.2f})", fontsize=14, fontweight='bold')
plt.xlabel("Date", fontsize=12)
plt.ylabel("Revenue", fontsize=12)
plt.legend(fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ===============================
# ⚙ MA Model
# ===============================
print("\n" + "="*60)
print("🟡 MA MODEL - Uses only past forecast errors")
print("="*60)
print("Formula: Y_t = μ + θ1*ε(t-1) + θ2*ε(t-2) + ... + ε_t")
print("Problem: Ignores trend entirely - predictions flatten out")

ma_model = ARIMA(train, order=(0,0,5)).fit()
ma_pred = ma_model.predict(start=len(train), end=len(series)-1)

ma_mse = mean_squared_error(test, ma_pred)
ma_mae = mean_absolute_error(test, ma_pred)

print(f"\n📊 MA Model Results:")
print(f"   MSE: {ma_mse:.2f}")
print(f"   MAE: {ma_mae:.2f}")
print(f"   First 5 Predictions: {ma_pred[:5]}")

plt.figure(figsize=(14,5))
plt.plot(test.index, test.values, label="Actual Future Data", linewidth=2.5, color='green', marker='o', markersize=4)
plt.plot(test.index, ma_pred, label="MA Predictions", linewidth=2, linestyle='--', color='orange', marker='s', markersize=3)
plt.title(f"MA Model Prediction (MAE: {ma_mae:.2f})", fontsize=14, fontweight='bold')
plt.xlabel("Date", fontsize=12)
plt.ylabel("Revenue", fontsize=12)
plt.legend(fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ===============================
# ⚙ ARMA Model
# ===============================
print("\n" + "="*60)
print("🟠 ARMA MODEL - Combines AR + MA")
print("="*60)
print("Formula: Y_t = c + φ1*Y(t-1) + ... + θ1*ε(t-1) + ... + ε_t")
print("Problem: Still assumes stationarity - struggles with strong trends")

arma_model = ARIMA(train, order=(5,0,5)).fit()
arma_pred = arma_model.predict(start=len(train), end=len(series)-1)

arma_mse = mean_squared_error(test, arma_pred)
arma_mae = mean_absolute_error(test, arma_pred)

print(f"\n📊 ARMA Model Results:")
print(f"   MSE: {arma_mse:.2f}")
print(f"   MAE: {arma_mae:.2f}")
print(f"   First 5 Predictions: {arma_pred[:5]}")

plt.figure(figsize=(14,5))
plt.plot(test.index, test.values, label="Actual Future Data", linewidth=2.5, color='green', marker='o', markersize=4)
plt.plot(test.index, arma_pred, label="ARMA Predictions", linewidth=2, linestyle='--', color='purple', marker='s', markersize=3)
plt.title(f"ARMA Model Prediction (MAE: {arma_mae:.2f})", fontsize=14, fontweight='bold')
plt.xlabel("Date", fontsize=12)
plt.ylabel("Revenue", fontsize=12)
plt.legend(fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ===============================
# 🧠 ARIMA Model
# ===============================
print("\n" + "="*60)
print("🟢 ARIMA MODEL - The Complete Solution")
print("="*60)
print("Formula: Δ^d Y_t = c + φ1*ΔY(t-1) + ... + θ1*ε(t-1) + ε_t")
print("Where: ΔY_t = Y_t - Y(t-1) removes trend through differencing")
print("Advantage: Handles trend AND autocorrelation perfectly!")

arima_model = ARIMA(train, order=(5,1,5)).fit()
arima_pred = arima_model.predict(start=len(train), end=len(series)-1)

arima_mse = mean_squared_error(test, arima_pred)
arima_mae = mean_absolute_error(test, arima_pred)

print(f"\n📊 ARIMA Model Results:")
print(f"   MSE: {arima_mse:.2f}")
print(f"   MAE: {arima_mae:.2f}")
print(f"   First 5 Predictions: {arima_pred[:5]}")

plt.figure(figsize=(14,5))
plt.plot(test.index, test.values, label="Actual Future Data", linewidth=2.5, color='green', marker='o', markersize=4)
plt.plot(test.index, arima_pred, label="ARIMA Predictions", linewidth=2, linestyle='--', color='blue', marker='s', markersize=3)
plt.title(f"ARIMA Model Prediction (MAE: {arima_mae:.2f}) ✅ BEST!", fontsize=14, fontweight='bold')
plt.xlabel("Date", fontsize=12)
plt.ylabel("Revenue", fontsize=12)
plt.legend(fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ===============================
# 📊 COMPARISON PLOT - All Models
# ===============================
plt.figure(figsize=(16,7))
plt.plot(test.index, test.values, label="Actual Data", linewidth=3, color='black', marker='o', markersize=5, zorder=5)
plt.plot(test.index, ar_pred, label=f"AR (MAE: {ar_mae:.2f})", linewidth=2, linestyle='--', alpha=0.8, marker='x')
plt.plot(test.index, ma_pred, label=f"MA (MAE: {ma_mae:.2f})", linewidth=2, linestyle='--', alpha=0.8, marker='+')
plt.plot(test.index, arma_pred, label=f"ARMA (MAE: {arma_mae:.2f})", linewidth=2, linestyle='--', alpha=0.8, marker='d')
plt.plot(test.index, arima_pred, label=f"ARIMA (MAE: {arima_mae:.2f}) ⭐", linewidth=2.5, linestyle='-', color='blue', marker='s', markersize=4)

plt.title("Model Comparison: ARIMA vs AR vs MA vs ARMA", fontsize=16, fontweight='bold')
plt.xlabel("Date", fontsize=13)
plt.ylabel("Revenue ($1000s)", fontsize=13)
plt.legend(fontsize=12, loc='upper left')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ===============================
# 📈 Performance Summary Table
# ===============================
print("\n" + "="*60)
print("📊 FINAL PERFORMANCE COMPARISON")
print("="*60)
results = pd.DataFrame({
    'Model': ['AR', 'MA', 'ARMA', 'ARIMA'],
    'MSE': [ar_mse, ma_mse, arma_mse, arima_mse],
    'MAE': [ar_mae, ma_mae, arma_mae, arima_mae]
})
results = results.sort_values('MAE')
results['Winner'] = [''] * len(results)
results.loc[results['MAE'].idxmin(), 'Winner'] = '🏆 BEST'

print(results.to_string(index=False))
print("="*60)

improvement = ((ar_mae - arima_mae) / ar_mae) * 100
print(f"\n✅ ARIMA is {improvement:.1f}% better than AR model!")
print(f"✅ ARIMA MAE: {arima_mae:.2f} vs AR MAE: {ar_mae:.2f}")

# ===============================
# 🤖 AUTO ARIMA (Best Parameters)
# ===============================
print("\n" + "="*60)
print("🤖 AUTO ARIMA - Automatic Parameter Selection")
print("="*60)
auto = auto_arima(train, seasonal=False, trace=True, suppress_warnings=True)
print("\n📋 Best Model Summary:")
print(auto.summary())