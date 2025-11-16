# ------------------------------------------------------------------
# File: 02_stationarity_analysis.py
# Author: Shardul Inamdar

# Description: Tests for stationarity using the ADF test and
#              applies differencing to make the series stationary.
# ------------------------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller

# --- Configuration ---
CLEANED_DATA_PATH = 'gscpi_cleaned_data.csv'

def perform_adf_test(series, title):
    """Performs and prints the results of the Augmented Dickey-Fuller test."""
    print(f"\n--- Augmented Dickey-Fuller Test on {title} ---")
    result = adfuller(series.dropna()) # dropna() is important for differenced series
    
    print(f'ADF Statistic: {result[0]}')
    print(f'p-value: {result[1]}')
    print('Critical Values:')
    for key, value in result[4].items():
        print(f'\t{key}: {value}')

    if result[1] <= 0.05:
        print("\nConclusion: The series is likely stationary (Reject H₀)")
    else:
        print("\nConclusion: The series is likely non-stationary (Fail to Reject H₀)")
    
    return result[1]

def main():
    """Main function to run the stationarity analysis."""
    print("\n--- Running Script 02: Stationarity Analysis ---")
    
    # Set plot style
    sns.set_style('whitegrid')
    
    # Load the cleaned data
    df = pd.read_csv(CLEANED_DATA_PATH, index_col='Date', parse_dates=True)
    
    # 1. Test original series
    perform_adf_test(df['GSCPI'], 'Original GSCPI Data')
    
    # 2. Apply differencing
    df['GSCPI_diff'] = df['GSCPI'].diff()
    
    # 3. Plot the differenced series
    plt.figure(figsize=(14, 7))
    plt.plot(df.index, df['GSCPI_diff'], label='First-Differenced GSCPI')
    plt.title('First-Differenced GSCPI (Stationary)', fontsize=16)
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Change in Index Value', fontsize=12)
    plt.axhline(0, color='red', linestyle='--', linewidth=0.8)
    plt.legend()
    plt.savefig('gscpi_differenced_plot.png')
    plt.show()
    
    # 4. Test the differenced series for stationarity
    p_value_diff = perform_adf_test(df['GSCPI_diff'], 'Differenced GSCPI Data')
    
    if p_value_diff <= 0.05:
        print("\nStationarity achieved. Saving the stationary data.")
        # Save the stationary data for the next script
        df.to_csv('gscpi_stationary_data.csv')
    else:
        print("\nSeries is still not stationary. Further differencing may be needed.")

if __name__ == "__main__":
    main()