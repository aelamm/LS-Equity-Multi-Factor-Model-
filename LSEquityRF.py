import requests
import io
import yfinance as yf
import pandas as pd
import numpy as np
import scipy.stats as stats
from sklearn.ensemble import RandomForestRegressor
import warnings

warnings.filterwarnings('ignore')

class MLEquityModel:
    def __init__(self, tickers, sector_map, benchmark='SPY', start_date='2018-01-01', end_date='2024-01-01'):
        """
        Multi-Strategy Engine: Machine Learning (Random Forest) + Regime Switching
        """
        self.tickers = tickers
        self.sector_map = sector_map
        self.benchmark = benchmark
        self.start_date = start_date
        self.end_date = end_date
        self.tc_bps = 0.00015 

    def fetch_data(self):
        raw_data = yf.download(self.tickers, start=self.start_date, end=self.end_date, progress=False)
        
        # Safe extraction of adjusted prices
        if 'Adj Close' in raw_data and not raw_data['Adj Close'].isna().all().all():
            data = raw_data['Adj Close']
        elif 'Close' in raw_data:
            data = raw_data['Close']
        else:
            data = raw_data
            
        self.prices = data.ffill()
        
        # Cleaning empty tickers (Basic Survivorship Bias mitigation)
        valid_columns = self.prices.dropna(axis=1, how='all').columns
        self.prices = self.prices[valid_columns]
        self.tickers = list(valid_columns) # Update the official list

        print(f"📥 Isolated download of Benchmark ({self.benchmark})...")
        bmk_data = yf.download(self.benchmark, start=self.start_date, end=self.end_date, progress=False)
        
        # Yahoo Finance fix: use .all().all() for safety
        if 'Adj Close' in bmk_data and not bmk_data['Adj Close'].isna().all().all():
            bmk_prices = bmk_data['Adj Close']
        else:
            bmk_prices = bmk_data['Close']
            
        # Security: Force 1D format (Series) if a DataFrame is returned
        if isinstance(bmk_prices, pd.DataFrame):
            bmk_prices = bmk_prices.iloc[:, 0]
            
        self.bmk_prices = bmk_prices.ffill().dropna()
        
        self.returns = self.prices.pct_change().fillna(0)
        self.bmk_returns = self.bmk_prices.pct_change().fillna(0)
        
        # Strict mathematical alignment of calendars (prevents KeyErrors due to holidays)
        common_dates = self.returns.index.intersection(self.bmk_returns.index)
        self.returns = self.returns.loc[common_dates]
        self.prices = self.prices.loc[common_dates]
        self.bmk_returns = self.bmk_returns.loc[common_dates]
        
        print(f" Data ready and aligned: {len(common_dates)} trading days.")

    def calculate_features_and_target(self):
        print("Calculating Features and Target (1-Month Horizon)...")
        
        # 1. Classic Momentum
        self.mom = self.prices.shift(21).pct_change(231)
        
        # 2. Trend Quality (Rolling Sharpe Ratio)
        roll_mean = self.returns.rolling(252).mean()
        roll_std = self.returns.rolling(252).std().replace(0, 1e-8)
        self.qual = roll_mean / roll_std
        
        # 3. Cross-Sectional MACD Acceleration
        ema_20 = self.prices.ewm(span=20, adjust=False).mean()
        ema_60 = self.prices.ewm(span=60, adjust=False).mean()
        self.accel = (ema_20 - ema_60) / ema_60
        
        # The AI completely ignores daily noise.
        self.target = self.prices.shift(-20) / self.prices - 1

    def train_ml_model(self):
        print("Formatting data for Machine Learning...")
        
        # Pandas Fix: Explicitly name columns after unstack()
        stacked_mom = self.mom.unstack().reset_index()
        stacked_mom.columns = ['Ticker', 'Date', 'MOM']
        
        stacked_qual = self.qual.unstack().reset_index()
        stacked_qual.columns = ['Ticker', 'Date', 'QUAL']
        
        stacked_accel = self.accel.unstack().reset_index()
        stacked_accel.columns = ['Ticker', 'Date', 'ACCEL']
        
        stacked_target = self.target.unstack().reset_index()
        stacked_target.columns = ['Ticker', 'Date', 'TARGET']
        
        df_ml = pd.DataFrame({
            'Ticker': stacked_mom['Ticker'],
            'Date': stacked_mom['Date'],
            'MOM': stacked_mom['MOM'],
            'QUAL': stacked_qual['QUAL'],
            'ACCEL': stacked_accel['ACCEL'],
            'TARGET': stacked_target['TARGET']
        }).dropna()
        
        # Strict Train/Test split to avoid Look-Ahead Bias
        train_mask = df_ml['Date'] < '2021-01-01'
        df_train = df_ml[train_mask]
        
        X_train = df_train[['MOM', 'QUAL', 'ACCEL']]
        y_train = df_train['TARGET']
        
        # Random Forest: Limited to max_depth=5 to prevent overfitting
        self.rf = RandomForestRegressor(n_estimators=30, max_depth=5, random_state=42, n_jobs=-1)
        self.rf.fit(X_train, y_train)
        
        print("\nFactor Importance learned by the AI:")
        for feat, imp in zip(['MOM', 'QUAL', 'ACCEL'], self.rf.feature_importances_):
            print(f"   - {feat}: {imp*100:.1f}%")
            
        # Prediction over the entire history
        X_all = df_ml[['MOM', 'QUAL', 'ACCEL']]
        df_ml['ML_Prediction'] = self.rf.predict(X_all)
        
        # Re-pivot to return to (Dates x Tickers) format
        ml_signal = df_ml.pivot(index='Date', columns='Ticker', values='ML_Prediction')
        
        all_sectors = set(self.sector_map.values())
        sector_z = pd.DataFrame(np.nan, index=ml_signal.index, columns=ml_signal.columns)
        
        for sector in all_sectors:
            tickers_in_sector = [t for t, s in self.sector_map.items() if s == sector and t in ml_signal.columns]
            if not tickers_in_sector:
                continue
            
            sub_signal = ml_signal[tickers_in_sector]
            ranks = sub_signal.rank(axis=1, pct=True)
            mapped_z = stats.norm.ppf(ranks.clip(0.01, 0.99))
            sector_z[tickers_in_sector] = mapped_z
            
        self.ml_z_score = sector_z

    def regime_switching(self):
        bmk_cum_ret = (1 + self.bmk_returns).cumprod()
        bmk_ma200 = bmk_cum_ret.rolling(200).mean()
        
        # 1 = Bull Market (Price > MA200), 0 = Bear Market
        self.regime = (bmk_cum_ret > bmk_ma200).astype(int)

    def construct_portfolio(self):
        print(" Dynamic Portfolio Construction (Low Frequency)...")
        
        # MASSIVE smoothing of the Z-signal (20 days) to kill Turnover
        smoothed_z = self.ml_z_score.rolling(window=20, min_periods=1).mean()
        
        # --- ALPHA THRESHOLDING (Strict barrier) ---
        threshold = 0.20 
        smoothed_z = smoothed_z.where(smoothed_z.abs() > threshold, 0)
        
        # Risk Parity (Inverse Volatility)
        asset_volatility = self.returns.rolling(window=60, min_periods=20).std() * np.sqrt(252)
        risk_adjusted_signal = smoothed_z / asset_volatility.replace(0, np.nan)
        
        # Basic Dollar-Neutral centering
        centered_signal = risk_adjusted_signal.sub(risk_adjusted_signal.mean(axis=1), axis=0)
        gross_exposure = centered_signal.abs().sum(axis=1).replace(0, 1)
        base_weights = centered_signal.div(gross_exposure, axis=0)
        
        # --- REGIME SWITCHING OVERLAY (Vectorized and Fixed) ---
        long_weights = base_weights.where(base_weights > 0, 0)
        short_weights = base_weights.where(base_weights < 0, 0)
        
        # Bull Market: +20% on Longs, -20% on Shorts (Net Long Bias)
        bull_allocation = (long_weights * 1.20) + (short_weights * 0.80)
        # Bear Market: 2x Leverage but strictly Market Neutral
        bear_allocation = base_weights * 2.0 
        
        regime_series = self.regime.reindex(base_weights.index).fillna(0)
        is_bull_mask = (regime_series == 1).values[:, None] # Shape (N, 1) for broadcasting
        
        target_allocation = pd.DataFrame(
            np.where(is_bull_mask, bull_allocation.values, bear_allocation.values),
            index=base_weights.index,
            columns=base_weights.columns
        )
        
        # Extended 10-day VWAP smoothing for slow institutional entries/exits
        smoothed_allocation = target_allocation.rolling(window=10, min_periods=1).mean()
        self.target_weights = smoothed_allocation.shift(1).fillna(0)

    def calculate_performance_and_metrics(self):
        
        test_mask = self.returns.index >= '2021-01-01'
        weights_test = self.target_weights[test_mask]
        returns_test = self.returns[test_mask]
        
        gross_returns = (weights_test * returns_test).sum(axis=1)
        turnover = weights_test.diff().abs().sum(axis=1)
        
        # Massive impact of fees taken into account
        tc_impact = turnover * self.tc_bps
        net_returns = gross_returns - tc_impact
        
        if len(net_returns) < 2: return
        
        ann_return = net_returns.mean() * 252
        ann_vol = net_returns.std() * np.sqrt(252)
        sharpe = ann_return / ann_vol if ann_vol > 0 else 0
        
        cum_ret = (1 + net_returns).cumprod()
        drawdowns = (cum_ret - cum_ret.cummax()) / cum_ret.cummax()
        max_dd = drawdowns.min()
        
        gross_exp = weights_test.abs().sum(axis=1).mean()
        net_exp = weights_test.sum(axis=1).mean()
        
        print("\n" + "="*60)
        print("ML & REGIME-SWITCHING PORTFOLIO (2021-2024)")
        print("="*60)
        print("--- 1. OUT-OF-SAMPLE PERFORMANCE ---")
        print(f"Annualized Return   : {ann_return*100:>7.2f}%")
        print(f"Annual Volatility   : {ann_vol*100:>7.2f}%")
        print(f"Sharpe Ratio        : {sharpe:>7.2f}")
        print(f"Max Drawdown        : {max_dd*100:>7.2f}%")
        
        print("\n--- 2. EXECUTION & REGIME ---")
        print(f"Gross Exposure      : {gross_exp*100:>7.2f}%")
        print(f"Net Exposure        : {net_exp*100:>7.2f}% (Dynamic Bias)")
        print(f"Daily Turnover      : {turnover.mean()*100:>7.2f}%")
        print("="*60 + "\n")

def get_sp500_data():
    url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
    headers = {'User-Agent': 'Mozilla/5.0'}
    response = requests.get(url, headers=headers)
    table = pd.read_html(io.StringIO(response.text))[0]
    
    # Fixing symbols for Yahoo Finance
    table['Symbol'] = table['Symbol'].str.replace('.', '-')
    
    tickers = table['Symbol'].tolist()
    sector_map = dict(zip(table['Symbol'], table['GICS Sector']))
    return tickers, sector_map

if __name__ == "__main__":
    sp500_tickers, sp500_sectors = get_sp500_data()
    
    # Limit to 200 stocks so the Random Forest trains in under 2 minutes
    model = MLEquityModel(
        tickers=sp500_tickers[:200], 
        sector_map=sp500_sectors, 
        benchmark='SPY', 
        start_date='2018-01-01', 
        end_date='2024-01-01'
    )
    
    model.fetch_data()
    model.calculate_features_and_target()
    model.train_ml_model()
    model.regime_switching()
    model.construct_portfolio()
    model.calculate_performance_and_metrics()