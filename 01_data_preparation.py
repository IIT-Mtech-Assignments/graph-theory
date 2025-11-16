# ------------------------------------------------------------------
# File: 01_data_preparation.py
# Author: Shardul Inamdar

# Description: Loads, cleans, and performs initial exploratory
#              data analysis on the GSCPI dataset.
# ------------------------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose

# --- Configuration ---
FILE_PATH = 'gscpi_data.xls'
SHEET_NAME = 'GSCPI Monthly Data'

def load_and_clean_data(file_path, sheet_name):
    """Loads the GSCPI data from an Excel file and performs robust cleaning."""
    try:
        # Load the raw data first to inspect it
        raw_df = pd.read_excel(file_path, sheet_name=sheet_name)
        print("File loaded successfully! Here's a raw preview:")
        print(raw_df.head(10)) # Print the first 10 rows to see the structure
    except Exception as e:
        print(f"Error loading file: {e}")
        return None

    # --- Find the actual start of the data ---
    # We'll search for the first row where the 'Date' column is a valid date.
    # The first column is usually the date column. Let's find its name.
    date_col_name = raw_df.columns[0]
    
    # Find the first row index that contains a valid date
    first_valid_row = 0
    for i, val in enumerate(raw_df[date_col_name]):
        try:
            # Try to convert the value to a datetime object
            pd.to_datetime(val)
            first_valid_row = i
            print(f"\nData appears to start on row index: {first_valid_row}")
            break
        except (ValueError, TypeError):
            # This is not a date, continue searching
            continue
            
    # --- Reload the data, skipping the header rows ---
    # We now know how many rows to skip
    df = pd.read_excel(file_path, sheet_name=sheet_name, skiprows=first_valid_row)
    
    # --- Standard Cleaning Steps ---
    # The first two columns should be 'Date' and 'GSCPI'
    # Let's rename them explicitly
    df = df.iloc[:, :2] # Select only the first two columns
    df.columns = ['Date', 'GSCPI'] # Assign new names

    # Convert 'Date' column to datetime objects
    df['Date'] = pd.to_datetime(df['Date'])

    # Set 'Date' as the index
    df.set_index('Date', inplace=True)

    # Handle any potential missing values
    df.dropna(inplace=True)
    
    print("\nData successfully cleaned and formatted.")
    print("\nData Head:")
    print(df.head())
    print("\nData Info:")
    df.info()
    
    return df

def plot_time_series(df):
    """Plots the GSCPI time series."""
    plt.figure(figsize=(14, 7))
    plt.plot(df.index, df['GSCPI'], label='GSCPI')
    plt.title('Global Supply Chain Pressure Index (GSCPI) Over Time', fontsize=16)
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Index Value', fontsize=12)
    plt.axhline(0, color='red', linestyle='--', linewidth=0.8, label='Average Pressure')
    plt.legend()
    plt.savefig('gscpi_timeseries_plot.png') # Save the plot
    plt.show()

def plot_decomposition(df):
    """Performs and plots time series decomposition."""
    # Decompose the time series (period=12 for monthly data)
    decomposition = seasonal_decompose(df['GSCPI'], model='additive', period=12)
    
    fig = decomposition.plot()
    fig.set_size_inches(12, 8)
    plt.suptitle('Time Series Decomposition of GSCPI', y=0.95, fontsize=16)
    plt.savefig('gscpi_decomposition_plot.png') # Save the plot
    plt.show()

def main():
    """Main function to run the data preparation script."""
    print("--- Running Script 01: Data Preparation and Exploration ---")
    
    # Set plot style
    sns.set_style('whitegrid')
    
    gscpi_df = load_and_clean_data(FILE_PATH, SHEET_NAME)
    
    if gscpi_df is not None:
        plot_time_series(gscpi_df)
        plot_decomposition(gscpi_df)
        
        # Save the cleaned data for the next script
        gscpi_df.to_csv('gscpi_cleaned_data.csv')
        print("\nCleaned data saved to 'gscpi_cleaned_data.csv'")

if __name__ == "__main__":
    main()