import yfinance as yf
import pandas as pd
import os, time

RAW_DIR = 'data/raw'
os.makedirs(RAW_DIR, exist_ok=True)

# ── ALL TICKERS — Full universe (see Module B for complete list) ────────────
INDIAN_STOCKS = [
    'HDFCBANK.NS','ICICIBANK.NS','SBIN.NS','KOTAKBANK.NS','AXISBANK.NS',
    'BAJFINANCE.NS','CHOLAFIN.NS',                              # Financial
    'RELIANCE.NS','ONGC.NS','IOC.NS','BPCL.NS','GAIL.NS',
    'PETRONET.NS','IGL.NS',                                     # Oil & Gas
    'TCS.NS','INFY.NS','WIPRO.NS','HCLTECH.NS','TECHM.NS',
    'LTIM.NS','PERSISTENT.NS',                                  # IT
    'TATAMOTORS.NS','M&M.NS','MARUTI.NS','BAJAJ-AUTO.NS',
    'HEROMOTOCO.NS','EICHERMOT.NS','TVSMOTOR.NS',               # Auto
]
INDICES = ['^NSEI','^BSESN','^NSEBANK','^NSEIT','^CNXAUTO','^CNXFMCG','^CNXPHARMA']
US_MACRO = ['^GSPC','^IXIC','^DJI','DX-Y.NYB','^TNX','GC=F','BZ=F']
ASIAN    = ['000001.SS','000300.SS','^N225','^HSI','^STI','^AXJO','^KS11']
ALL_TICKERS = INDIAN_STOCKS + INDICES + US_MACRO + ASIAN

# ── Download 10 years for each ticker ───────────────────────────────────────
def download_all():
    failed = []
    for ticker in ALL_TICKERS:
        path = f'{RAW_DIR}/{ticker.replace("^","IDX_").replace(".","_")}.parquet'
        if os.path.exists(path):
            print(f'  SKIP {ticker} (cached)')
            continue
        try:
            df = yf.download(ticker, period='10y', interval='1d', auto_adjust=True)
            if len(df) < 100:
                print(f'  WARN {ticker}: only {len(df)} rows — skipping')
                failed.append(ticker)
                continue
            df.to_parquet(path)
            print(f'  OK   {ticker}: {len(df)} rows saved')
        except Exception as e:
            print(f'  FAIL {ticker}: {e}')
            failed.append(ticker)
        time.sleep(0.5)   # polite rate limiting
    print(f'\nDone. Failed: {failed}')

if __name__ == '__main__':
    download_all()
