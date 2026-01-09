import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from data_processor import download_data, preprocess_data, split_data
from model import build_hybrid_model

def run_experiment():
    # 1. Get Data
    # For demonstration, we'll use a larger random walk if yfinance is not available
    try:
        df = download_data('AAPL')
    except:
        print("Could not download data, using synthetic random walk...")
        df = pd.DataFrame({'Close': np.cumsum(np.random.randn(1000)) + 100})

    # 2. Preprocess
    window_size = 60
    X, y, scaler = preprocess_data(df, window_size)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # 3. Build & Train
    model = build_hybrid_model((X_train.shape[1], 1))
    print("Training model...")
    history = model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.1, verbose=1)

    # 4. Predict
    predictions = model.predict(X_test)
    
    # Invert scaling
    predictions_unscaled = scaler.inverse_transform(predictions)
    y_test_unscaled = scaler.inverse_transform(y_test.reshape(-1, 1))

    # 5. Evaluate
    rmse = np.sqrt(mean_squared_error(y_test_unscaled, predictions_unscaled))
    mae = mean_absolute_error(y_test_unscaled, predictions_unscaled)
    
    print(f"\nModel Evaluation:")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAE: {mae:.2f}")

    # 6. Visualize
    plot_results(y_test_unscaled, predictions_unscaled)

def plot_results(actual, predicted):
    plt.figure(figsize=(12, 6))
    plt.plot(actual, color='blue', label='Actual Stock Price')
    plt.plot(predicted, color='red', label='Predicted Stock Price')
    plt.title('Stock Price Prediction: Actual vs Predicted')
    plt.xlabel('Time')
    plt.ylabel('Price')
    plt.legend()
    plt.savefig('prediction_plot.png')
    print("Plot saved as prediction_plot.png")

if __name__ == "__main__":
    run_experiment()
