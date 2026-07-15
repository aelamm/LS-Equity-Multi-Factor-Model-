# L/S Equity Multi Factor Model

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange.svg)
![Finance](https://img.shields.io/badge/Domain-Quantitative%20Finance-green.svg)



This repository contains a Long/Short Equity quantitative trading engine leveraging non-linear Machine Learning (Random Forest), rigorous risk constraints (Sector Neutrality, Risk Parity), and macroeconomic regime-switching.

Rather than claiming to extract elusive, scalable **Alpha** ($\alpha$) from highly efficient mega-cap markets, the primary goal of this project is to **empirically demonstrate the limitations of classical and ML-based factor models** when restricted to basic, publicly available data.

---

## 🧠 1. Architecture & Methodology

### A. Data Acquisition & Bias Mitigation
Testing a strategy on the *current* S&P 500 constituents over the last decade introduces **Survivorship Bias** (ignoring delisted or bankrupt companies). To mitigate this at scale:
* The engine dynamically fetches and cleans price data.
* Calendars are strictly aligned via index intersection with the benchmark (SPY) to prevent `KeyError` exceptions caused by holiday trading halts.

### B. Feature Engineering & Stationarity
Machine Learning algorithms cannot process raw asset prices because they are **non-stationary** (they have no fixed mean/variance). Instead, we engineer stationary mathematical derivatives (Factors):
1. **MOM (Momentum 12M-1M):** Price inertia. Excludes the most recent month to avoid short-term mean-reversal effects.
2. **QUAL (Trend Quality):** A rolling Sharpe ratio (Annualized Return / Annualized Volatility) rewarding smooth, low-volatility uptrends.
3. **ACCEL (MACD Acceleration):** Cross-sectional velocity comparing fast (20-day) and slow (60-day) Exponential Moving Averages.

**Target Variable:** The model predicts the **20-day (1 month) forward return**. Predicting daily returns generates excessive noise and friction costs.

### C. The Machine Learning Brain
Financial markets are highly non-linear. A **Random Forest Regressor** is used to capture complex interactions (e.g., "Momentum is only effective if Trend Quality is high").
* **Overfitting Prevention:** Tree depth is strictly capped (`max_depth=5`).
* **Look-Ahead Bias Prevention:** The model is trained on 2018-2020 data and evaluated strictly Out-Of-Sample (OOS) on 2021-2024.

---

## 🛡️ 2. Risk Management


* **Sector Neutrality (Rank-Based Z-Score):** During sector bubbles (e.g., Tech in 2021), naïve models become 100% Long on a single sector. This engine ranks and normalizes predictions *strictly within their GICS sectors*. The portfolio buys the best Tech stock *and* the best Energy stock, neutralizing sector-specific crash risks.
* **Risk Parity (Inverse Volatility):** The ML signal is divided by the asset's rolling 60-day volatility. Highly volatile assets (e.g., NVIDIA) receive proportionally less capital than low-volatility assets (e.g., Coca-Cola), ensuring equal risk contribution.

---

## ⚙️ 3. Microstructure & Macro Regime Overlay


* **VWAP Execution Smoothing:** Institutional-size orders move the market (Slippage). Target weights are smoothed over a 10-day rolling window to simulate Volume Weighted Average Price (VWAP) execution, crushing daily **Turnover** to ~6%.
* **Dynamic Beta (Macro Regime Switching):** Maintaining a strict Market-Neutral (0% net exposure) stance during massive Bull Markets causes the Short leg to bleed capital.
  * **Bull Market (SPY > 200-day MA):** The engine allows a "Net Long Bias" (e.g., 120% Long, 80% Short).
  * **Bear Market (SPY < 200-day MA):** The engine reverts to strict market neutrality to protect capital.

---

## 📈 4. Out-Of-Sample Performance (2021-2024)

The backtest incorporates **1.5 bps transaction costs** . 

| Metric | Result | Industry Context |
| :--- | :--- | :--- |
| **Annualized Return** | `+4.79%` | Pure Alpha (Net of SPY performance) |
| **Annual Volatility** | `8.37%` | Controlled risk profile |
| **Sharpe Ratio (Net)** | `0.57` | Highly robust for L/S Mega-Caps post-frictions |
| **Max Drawdown** | `-8.40%` | Capital preservation achieved |
| **Daily Turnover** | `6.86%` | Tradeable in reality |
| **Gross Exposure** | `125.6%` | Moderate leverage |

*(Note: The AI allocated 67.7% feature importance to Short-Term Acceleration over classical Momentum, adapting to post-COVID high-velocity market regimes).*

---



1. Clone the repository and install dependencies:
```bash
pip install pandas numpy scikit-learn yfinance scipy requests
