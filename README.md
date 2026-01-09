# Stock Price Prediction using Hybrid CNN-LSTM

This project implements a hybrid deep learning architecture that combines **Convolutional Neural Networks (CNN)** and **Long Short-Term Memory (LSTM)** networks to forecast stock prices. 

## Overview

Predicting stock market movements is a challenging time-series task. This model leverages:
- **CNN layers** to extract local spatial features and patterns from the price history.
- **LSTM layers** to capture long-term temporal dependencies and trends.
- **Feature Engineering**: Implements sliding window preprocessing to transform raw price data into supervised learning sequences.

## Features

- **Hybrid Architecture**: Uses `Conv1D` for feature extraction followed by `LSTM` for sequence modeling.
- **Real-world Data**: Integrated with `yfinance` to fetch live historical data from Yahoo Finance.
- **Evaluation**: Calculates **RMSE** (Root Mean Squared Error) and **MAE** (Mean Absolute Error) to quantify model accuracy.
- **Visualization**: Generates comparison plots of "Actual vs. Predicted" prices to visualize market trends.

## Project Structure

- `data_processor.py`: Downloads data, applies Min-Max scaling, and prepares sliding windows.
- `model.py`: Defines the CNN-LSTM deep learning model using TensorFlow/Keras.
- `train.py`: Main script for training, evaluation, and generating plots.
- `requirements.txt`: Python dependencies.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the training script to fetch data, train the model, and see results:

```bash
python train.py
```

Results including performance metrics and a `prediction_plot.png` will be generated in the project directory.

---
Designed for advanced financial time-series forecasting.
