import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import yfinance as yf

def download_data(ticker='AAPL', start='2020-01-01', end='2023-12-31'):
    """
    Downloads historical stock data using yfinance.
    """
    print(f"Downloading data for {ticker}...")
    df = yf.download(ticker, start=start, end=end)
    return df

def preprocess_data(df, window_size=60):
    """
    Prepares data for CNN-LSTM model.
    Scaling and creating sliding windows.
    """
    data = df.filter(['Close']).values
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    X, y = [], []
    for i in range(window_size, len(scaled_data)):
        X.append(scaled_data[i-window_size:i, 0])
        y.append(scaled_data[i, 0])
        
    X, y = np.array(X), np.array(y)
    
    # Reshape for CNN-LSTM: [samples, time_steps, features]
    # CNN expects [samples, time_steps, features]
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    
    return X, y, scaler

def split_data(X, y, split_ratio=0.8):
    train_size = int(len(X) * split_ratio)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Test with synthetic if no internet, but logic is for real data
    df = pd.DataFrame({'Close': np.random.rand(200)})
    X, y, scaler = preprocess_data(df)
    print(f"Prepared data shape: {X.shape}")
