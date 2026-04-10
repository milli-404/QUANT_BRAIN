import yfinance as yf
import pandas as pd
import logging

logger = logging.getLogger(__name__)

class DataFetcher:
    def __init__(self):
        pass

    def fetch_yfinance_data(self, ticker: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
        """
        Fetch OHLCV data from yfinance.
        """
        logger.info(f"Fetching data for {ticker} (Period: {period}, Interval: {interval})")
        df = yf.download(ticker, period=period, interval=interval, progress=False)
        
        if df.empty:
            logger.warning(f"No data returned for {ticker}")
            return df
            
        # Standardize column names
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
            
        df = df.rename(columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
            "Adj Close": "adj_close"
        })
        
        # Lowercase all columns as a safety fallback
        df.columns = [str(c).lower() for c in df.columns]
        
        required_cols = ["open", "high", "low", "close", "volume"]
        if "adj_close" in df.columns:
            required_cols.append("adj_close")
        elif "adj close" in df.columns:
            df["adj_close"] = df["adj close"]
            required_cols.append("adj_close")
        else:
            df["adj_close"] = df["close"]
            required_cols.append("adj_close")
            
        # Filter only existant columns from required 
        available = [c for c in required_cols if c in df.columns]
        df = df[available].copy()
        df.index.name = "timestamp"
        return df

fetcher = DataFetcher()
