# model_core.py
# Backend: fractional differencing + LSTM pipeline
# Requirements: numpy,pandas,scikit-learn,yfinance,matplotlib,tensorflow,joblib

import os
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
import joblib

def get_frac_weights(d, thresh=1e-8, max_k=500):
    w = [1.0]
    k = 1
    while True:
        wk = -w[-1] * (d - (k - 1)) / k
        if abs(wk) < thresh or k >= max_k:
            break
        w.append(wk); k += 1
    return np.array(w[::-1])  # reversed: most recent first

def frac_diff_series(series, d, thresh=1e-8):
    x = np.asarray(series, dtype=float)
    w = get_frac_weights(d, thresh)
    L = len(w)
    out = np.full(len(x), np.nan)
    for i in range(L-1, len(x)):
        window = x[i-L+1:i+1].ravel().astype(float)  # ensure 1-D float
        out[i] = float(np.dot(w, window))
    return pd.Series(out, index=series.index)

def invert_frac_diff(pred_fd, seed_prices, d, thresh=1e-8):
    # seed_prices: list/array of last (K-1) known original prices before first pred
    w = get_frac_weights(d, thresh)
    K = len(w)
    combined = list(seed_prices)[:]  # initial known values (len = K-1)
    recon = []
    for val in pred_fd:
        s = 0.0
        for j in range(1, K):
            idx = len(combined) - j
            xprev = combined[idx] if idx >= 0 else 0.0
            s += w[j] * xprev
        xt = (val - s) / w[0]
        combined.append(xt)
        recon.append(xt)
    return np.array(recon)

def load_data(ticker=None, csv_path=None, start="2015-01-01", end=None):
    if csv_path:
        df = pd.read_csv(csv_path, parse_dates=['Date'])
        df.set_index('Date', inplace=True)
    else:
        end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    df = df[['Open','High','Low','Close','Volume']].dropna()
    return df

def build_features(df):
    df = df.copy()
    df['ret'] = df['Close'].pct_change()
    df['logret'] = np.log(df['Close']).diff()
    df['SMA10'] = df['Close'].rolling(10).mean()
    df['SMA50'] = df['Close'].rolling(50).mean()
    df['vol_10'] = df['ret'].rolling(10).std()
    df = df.dropna()
    return df

def make_sequences(X, y, lookback=30):
    Xs, ys = [], []
    for i in range(lookback, len(X)):
        Xs.append(X[i-lookback:i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)

def run_pipeline(ticker='AAPL', csv_path=None, d=0.4, lookback=30, epochs=20, save_model=False, model_name=None):
    """
    Returns dict:
      {
        'mse':..., 'mape':..., 'true_prices': np.array, 'predicted_prices': np.array,
        'test_dates': list_of_dates (strings)
      }
    """
    # 1) load + features
    df = load_data(ticker=ticker, csv_path=csv_path)
    df_feat = build_features(df)
    close = df_feat['Close']

    # 2) fractional diff on Close
    fd_close = frac_diff_series(close, d).dropna()
    # align features to fd_close index
    features_df = df_feat.loc[fd_close.index].copy()

    # Compose X (fd_close + some technical features)
    X_raw = pd.concat([fd_close.rename('fd_close'), features_df[['SMA10','SMA50','vol_10']]], axis=1).dropna()
    # Ensure column names are strings (fixes sklearn feature-name issue)
    X_raw.columns = X_raw.columns.astype(str)

    # Prepare Y (target is fd_close aligned)
    Y_raw = X_raw['fd_close'].values.reshape(-1,1)  # numpy array

    # Scale
    scalerX = MinMaxScaler()
    scalerY = MinMaxScaler()
    X_scaled = scalerX.fit_transform(X_raw.values)   # use values to avoid DataFrame-name issues
    Y_scaled = scalerY.fit_transform(Y_raw)

    # sequences
    X_seq, y_seq = make_sequences(X_scaled, Y_scaled, lookback)
    if len(X_seq) < 10:
        raise ValueError("Not enough data after preprocessing. Try earlier start date or smaller lookback.")

    split = int(0.8 * len(X_seq))
    X_train, X_test = X_seq[:split], X_seq[split:]
    y_train, y_test = y_seq[:split], y_seq[split:]

    # 3) model
    n_features = X_train.shape[2]
    model = Sequential([
        LSTM(64, input_shape=(lookback, n_features), return_sequences=False),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=epochs, batch_size=32, validation_data=(X_test, y_test), verbose=2)

    # 4) predict (in fd space)
    pred_scaled = model.predict(X_test).flatten()
    pred_fd = scalerY.inverse_transform(pred_scaled.reshape(-1,1)).flatten()
    true_fd = scalerY.inverse_transform(y_test.reshape(-1,1)).flatten()

    # 5) reconstruct predicted prices
    # find the first test-time index in X_raw
    first_target_pos = lookback + split  # index into X_raw rows for first predicted point
    # get dates for test points
    all_dates = list(X_raw.index)
    test_dates = all_dates[first_target_pos:first_target_pos + len(pred_fd)]

    # seed original prices: we need last K-1 known original Close values immediately before first prediction
    w = get_frac_weights(d)
    K = len(w)
    seed_start_pos = first_target_pos - (K - 1)
    if seed_start_pos < 0:
        # use earliest available K-1 closes (fallback)
        seeds = close.iloc[:K-1].values.tolist()
    else:
        # map seed positions back to close index (X_raw index aligned to fd_close.index)
        seed_indices = X_raw.index[seed_start_pos:first_target_pos]
        seeds = close.loc[seed_indices].values.tolist()
    reconstructed = invert_frac_diff(pred_fd, seeds, d)

    # get true prices for same window
    true_prices = close.loc[test_dates].values





    

    # metrics
    mse = mean_squared_error(true_prices, reconstructed)
    mape = mean_absolute_percentage_error(true_prices, reconstructed)

    # save artifacts if requested
    os.makedirs("models", exist_ok=True)
    if save_model:
        mname = model_name or f"models/model_{ticker}_d{d}.h5"
        model.save(mname)
        joblib.dump(scalerX, os.path.join("models", f"{ticker}_scalerX.pkl"))
        joblib.dump(scalerY, os.path.join("models", f"{ticker}_scalerY.pkl"))

    # prepare return
    res = {
        'mse': float(mse),
        'mape': float(mape),
        'true_prices': true_prices.tolist(),
        'predicted_prices': reconstructed.tolist(),
        'test_dates': [d.strftime("%Y-%m-%d") for d in test_dates]
    }
    return res
