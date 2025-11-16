# ------------------------------------------------------------------
# File: 05_sarima_modeling.py
# Author: Shardul Inamdar

# Description: Builds and evaluates a SARIMA model to test for
#              seasonal patterns in the GSCPI data.
# ------------------------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

# --- Configuration ---
CLEANED_DATA_PATH = 'gscpi_cleaned_data.csv'
# Non-seasonal order (p,d,q) from our previous analysis
ORDER = (2, 0, 0)
# Seasonal order (P,D,Q,m) - m=12 for monthly data
SEASONAL_ORDER = (1, 0, 1, 12) 

def main():
    """Main function to build and evaluate the SARIMA model."""
    print("\n--- Running Script 05: SARIMA Modeling and Forecasting ---")
    
    sns.set_style('whitegrid')
    df = pd.read_csv(CLEANED_DATA_PATH, index_col='Date', parse_dates=True)
    series = df['GSCPI']
    
    train_size = len(series) - 24
    train, test = series[0:train_size], series[train_size:]
    
    print(f"\nFitting SARIMA model with order={ORDER} and seasonal_order={SEASONAL_ORDER}...")
    model = SARIMAX(train, order=ORDER, seasonal_order=SEASONAL_ORDER)
    results = model.fit(disp=False) # disp=False turns off convergence messages
    
    print("\n--- SARIMA Model Summary ---")
    print(results.summary())
    
    forecast = results.get_prediction(start=len(train), end=len(train) + len(test) - 1)
    forecast_mean = forecast.predicted_mean
    
    rmse = np.sqrt(mean_squared_error(test, forecast_mean))
    mae = mean_absolute_error(test, forecast_mean)
    print("\n--- Model Evaluation ---")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    
    plt.figure(figsize=(14, 7))
    plt.plot(train.index, train, label='Training Data')
    plt.plot(test.index, test, label='Actual Values (Test Set)', color='green')
    plt.plot(forecast_mean.index, forecast_mean, label='SARIMA Forecast', color='purple', linestyle='--')
    plt.title(f'GSCPI Forecast vs Actuals - SARIMA{ORDER}x{SEASONAL_ORDER}', fontsize=16)
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Index Value', fontsize=12)
    plt.legend()
    plt.savefig('sarima_forecast_plot.png')
    plt.show()

if __name__ == "__main__":
    main()