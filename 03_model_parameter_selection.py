# ------------------------------------------------------------------
# File: 03_model_parameter_selection.py
# Author: Shardul Inamdar

# Description: Generates ACF and PACF plots to help determine
#              the p and q parameters for the ARIMA model.
# ------------------------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# --- Configuration ---
CLEANED_DATA_PATH = 'gscpi_cleaned_data.csv'

def plot_acf_pacf(series):
    """
    Plots the Autocorrelation and Partial Autocorrelation functions.
    """
    # Set plot style
    sns.set_style('whitegrid')
    
    # Create a figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Plot ACF
    # lags=40 means we're checking correlations up to 40 months back
    plot_acf(series, lags=40, ax=ax1)
    ax1.set_title('Autocorrelation Function (ACF)')
    
    # Plot PACF
    plot_pacf(series, lags=40, ax=ax2)
    ax2.set_title('Partial Autocorrelation Function (PACF)')
    
    plt.tight_layout()
    plt.savefig('acf_pacf_plots.png')
    plt.show()

def main():
    """Main function to run the ACF/PACF analysis."""
    print("\n--- Running Script 03: Model Parameter Selection ---")
    
    # Load the cleaned, original data
    df = pd.read_csv(CLEANED_DATA_PATH, index_col='Date', parse_dates=True)
    
    # We use the original 'GSCPI' column because the ADF test showed it's stationary
    plot_acf_pacf(df['GSCPI'])
    
    print("\nACF and PACF plots have been generated and saved as 'acf_pacf_plots.png'.")
    print("Analyze these plots to determine the p and q values for the ARIMA model.")

if __name__ == "__main__":
    main()