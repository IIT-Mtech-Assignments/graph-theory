# ------------------------------------------------------------------
# File: 04_arima_modeling.py
# Author: Shardul Inamdar

# Description: Builds, trains, and evaluates an ARIMA(2,0,0) model
#              on the GSCPI data.
# ------------------------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

# --- Configuration ---
CLEANED_DATA_PATH = 'gscpi_cleaned_data.csv'
ARIMA_ORDER = (2, 0, 0) # Our chosen (p, d, q)

def main():
    """Main function to build and evaluate the ARIMA model."""
    print("\n--- Running Script 04: ARIMA Modeling and Forecasting ---")
    
    # Set plot style
    sns.set_style('whitegrid')
    
    # Load the cleaned, original data
    df = pd.read_csv(CLEANED_DATA_PATH, index_col='Date', parse_dates=True)
    series = df['GSCPI']
    
    # 1. Split data into training and testing sets
    # We'll use the last 24 months (2 years) for testing
    train_size = len(series) - 24
    train, test = series[0:train_size], series[train_size:]
    print(f"Training set size: {len(train)}")
    print(f"Testing set size: {len(test)}")
    
    # 2. Define and fit the ARIMA model on the training data
    print(f"\nFitting ARIMA model with order {ARIMA_ORDER}...")
    model = ARIMA(train, order=ARIMA_ORDER)
    results = model.fit()
    
    # Print the model summary
    print("\n--- ARIMA Model Summary ---")
    print(results.summary())
    
    # 3. Make predictions on the test set
    start_index = len(train)
    end_index = len(train) + len(test) - 1
    forecast = results.predict(start=start_index, end=end_index, typ='levels')
    
    # 4. Evaluate the model
    rmse = np.sqrt(mean_squared_error(test, forecast))
    mae = mean_absolute_error(test, forecast)
    print("\n--- Model Evaluation ---")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    
    # 5. Plot the results
    plt.figure(figsize=(14, 7))
    plt.plot(train.index, train, label='Training Data')
    plt.plot(test.index, test, label='Actual Values (Test Set)', color='green')
    plt.plot(forecast.index, forecast, label='ARIMA Forecast', color='red', linestyle='--')
    plt.title('GSCPI Forecast vs Actuals - ARIMA(2,0,0)', fontsize=16)
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Index Value', fontsize=12)
    plt.legend()
    plt.savefig('arima_forecast_plot.png')
    plt.show()

if __name__ == "__main__":
    main()