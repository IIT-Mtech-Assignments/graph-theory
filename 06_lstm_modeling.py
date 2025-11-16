# ------------------------------------------------------------------
# File: 06_lstm_modeling.py
# Author: Shardul Inamdar

# Description: Builds, trains, and evaluates an LSTM deep learning
#              model for forecasting the GSCPI.
# ------------------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# --- Configuration ---
CLEANED_DATA_PATH = 'gscpi_cleaned_data.csv'
LOOKBACK = 12 # Use the last 12 months to predict the next one

def create_dataset(dataset, look_back=1):
    """Create input sequences (X) and output values (y)."""
    dataX, dataY = [], []
    for i in range(len(dataset) - look_back):
        a = dataset[i:(i + look_back), 0]
        dataX.append(a)
        dataY.append(dataset[i + look_back, 0])
    return np.array(dataX), np.array(dataY)

def main():
    """Main function to build and evaluate the LSTM model."""
    print("\n--- Running Script 06: LSTM Modeling and Forecasting ---")
    
    sns.set_style('whitegrid')
    df = pd.read_csv(CLEANED_DATA_PATH, index_col='Date', parse_dates=True)
    dataset = df['GSCPI'].values.reshape(-1, 1)

    # 1. Scale the data
    scaler = MinMaxScaler(feature_range=(0, 1))
    dataset_scaled = scaler.fit_transform(dataset)

    # 2. Split into training and testing sets (on the scaled data)
    train_size = len(dataset_scaled) - 24
    train, test = dataset_scaled[0:train_size,:], dataset_scaled[train_size-LOOKBACK:,:]

    # 3. Create sequences
    trainX, trainY = create_dataset(train, LOOKBACK)
    testX, testY = create_dataset(test, LOOKBACK)

    # Reshape input to be [samples, time steps, features]
    trainX = np.reshape(trainX, (trainX.shape[0], trainX.shape[1], 1))
    testX = np.reshape(testX, (testX.shape[0], testX.shape[1], 1))

    # 4. Build the LSTM model
    print("\nBuilding and training the LSTM model...")
    model = Sequential()
    model.add(LSTM(50, input_shape=(LOOKBACK, 1))) # 50 LSTM units
    model.add(Dense(1)) # Output layer
    model.compile(loss='mean_squared_error', optimizer='adam')
    
    # Train the model
    model.fit(trainX, trainY, epochs=100, batch_size=32, verbose=0) # verbose=0 hides epoch logs
    print("Model training complete.")

    # 5. Make predictions
    train_predict = model.predict(trainX)
    test_predict = model.predict(testX)

    # 6. Invert predictions back to original scale
    train_predict = scaler.inverse_transform(train_predict)
    trainY_orig = scaler.inverse_transform([trainY])
    test_predict = scaler.inverse_transform(test_predict)
    testY_orig = scaler.inverse_transform([testY])

    # 7. Evaluate the model
    rmse = np.sqrt(mean_squared_error(testY_orig[0], test_predict[:,0]))
    mae = mean_absolute_error(testY_orig[0], test_predict[:,0])
    print("\n--- LSTM Model Evaluation ---")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")

    # 8. Plot the results
    plt.figure(figsize=(14, 7))
    # Use the original series for plotting the history
    original_series = df['GSCPI']
    test_dates = original_series.index[train_size:]

    plt.plot(original_series.index, original_series.values, label='Full Dataset History')
    plt.plot(test_dates, testY_orig[0], label='Actual Values (Test Set)', color='green', marker='.')
    plt.plot(test_dates, test_predict[:,0], label='LSTM Forecast', color='orange', linestyle='--')
    plt.title('GSCPI Forecast vs Actuals - LSTM Model', fontsize=16)
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Index Value', fontsize=12)
    plt.legend()
    plt.savefig('lstm_forecast_plot.png')
    plt.show()

if __name__ == "__main__":
    main()