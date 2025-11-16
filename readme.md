# Forecasting Global Supply Chain Pressure: A Comparative Analysis of ARIMA and LSTM Models

### Project for (MAL7430) Time Series Analysis

**Author:** Shardul Inamdar (M23CSA529)  
**Institution:** Indian Institute of Technology Jodhpur

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Methodology Workflow](#methodology-workflow)
4. [Technology Stack](#technology-stack)
5. [Setup and Installation](#setup-and-installation)
6. [How to Run the Analysis](#how-to-run-the-analysis)
7. [Results and Key Findings](#results-and-key-findings)
8. [Project File Structure](#project-file-structure)

---

## Project Overview

This project provides an end-to-end time series analysis and forecasting of the **Global Supply Chain Pressure Index (GSCPI)**. The GSCPI is a critical economic indicator developed by the Federal Reserve Bank of New York to measure the extent of disruptions in global supply chains.

The primary objective is to compare the forecasting performance of a classical statistical model, **ARIMA (Autoregressive Integrated Moving Average)**, against a modern deep learning model, **LSTM (Long Short-Term Memory)**. The analysis involves data cleaning, exploratory analysis, stationarity testing, model identification, training, and evaluation on a hold-out test set.

The key finding is that the simple, linear ARIMA(2,0,0) model achieves a level of forecasting accuracy that is statistically indistinguishable from the more complex LSTM network. This suggests that the GSCPI's dynamics are predominantly driven by its recent linear history, making the parsimonious ARIMA model the most effective and efficient choice for this forecasting task.

---

## Dataset

*   **Source:** Federal Reserve Bank of New York
*   **Name:** Global Supply Chain Pressure Index (GSCPI)
*   **Link:** [NY Fed GSCPI Page](https://www.newyorkfed.org/research/gscpi)
*   **Description:** The dataset is a monthly time series from January 1998 onwards. The index is standardized (z-score), representing deviations from the historical average. The raw data is provided in the `gscpi_data.xls` file.

---

## Methodology Workflow

The analysis is structured into a sequence of Python scripts, each performing a distinct step in the workflow:

1.  **Data Preparation (`01_data_preparation.py`):** Loads the raw Excel data, performs robust cleaning, handles date formatting, and conducts initial exploratory data analysis (EDA) by plotting the time series and its decomposition.
2.  **Stationarity Analysis (`02_stationarity_analysis.py`):** Formally tests the time series for stationarity using the Augmented Dickey-Fuller (ADF) test.
3.  **Model Parameter Selection (`03_model_parameter_selection.py`):** Generates Autocorrelation (ACF) and Partial Autocorrelation (PACF) plots to identify the optimal parameters (p, d, q) for the ARIMA model.
4.  **ARIMA Modeling (`04_arima_modeling.py`):** Builds, trains, and evaluates the selected ARIMA(2,0,0) model on a 24-month test set.
5.  **SARIMA Modeling (`05_sarima_modeling.py`):** Builds a SARIMA model as a point of comparison to test for significant seasonality. (Results showed this model overfit the data).
6.  **LSTM Modeling (`06_lstm_modeling.py`):** Prepares the data for deep learning (scaling and sequencing) and builds, trains, and evaluates an LSTM network.

---

## Technology Stack

*   **Language:** Python 3.11+
*   **Core Libraries:**
    *   `pandas` for data manipulation
    *   `statsmodels` for statistical modeling (ARIMA, SARIMA, ADF, ACF/PACF)
    *   `tensorflow` (with Keras) for building the LSTM model
    *   `scikit-learn` for data scaling and evaluation metrics
    *   `matplotlib` & `seaborn` for data visualization

A complete list of required packages is available in the `requirements.txt` file.

---

## Setup and Installation

To replicate this analysis, please follow these steps to set up the environment:

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/gscpi-time-series-forecast.git
    cd gscpi-time-series-forecast
    ```

2.  **Create and activate a virtual environment:**
    *   **On macOS/Linux:**
        ```bash
        python3 -m venv venv
        source venv/bin/activate
        ```
    *   **On Windows:**
        ```bash
        python -m venv venv
        .\venv\Scripts\activate
        ```

3.  **Install the required packages:**
    ```bash
    pip install -r requirements.txt
    ```

---

## How to Run the Analysis

The scripts are designed to be run sequentially. Each script saves its output (cleaned data files, plots) which may be used by the next script in the sequence.

Execute the scripts from your terminal in the following order:

```bash
python 01_data_preparation.py
python 02_stationarity_analysis.py
python 03_model_parameter_selection.py
python 04_arima_modeling.py
python 05_sarima_modeling.py
python 06_lstm_modeling.py
```

Each script will print its progress and findings to the console and save generated plots as `.png` files in the project directory.

---

## Results and Key Findings

The final comparison between the best statistical model (ARIMA) and the deep learning model (LSTM) yielded the following results on the 24-month hold-out test set:

| Metric | **ARIMA(2,0,0)** | **LSTM** |
| :--- | :--- | :--- |
| **RMSE** | 0.2559 | **0.2554** |
| **MAE** | **0.1964** | 0.2028 |

**Conclusion:** The performance of both models is nearly identical. The negligible difference in error metrics suggests that the complex, non-linear LSTM model did not provide a significant advantage over the simpler, more interpretable ARIMA model. The strong autoregressive nature of the GSCPI is effectively captured by the ARIMA(2,0,0) model, making it the recommended choice based on the principle of parsimony.

---

## Project File Structure

```
.
├── 01_data_preparation.py
├── 02_stationarity_analysis.py
├── 03_model_parameter_selection.py
├── 04_arima_modeling.py
├── 05_sarima_modeling.py
├── 06_lstm_modeling.py
├── gscpi_data.xls
├── README.md
├── requirements.txt
│
└── (Generated Files)/
    ├── gscpi_cleaned_data.csv
    ├── gscpi_stationary_data.csv
    ├── gscpi_timeseries_plot.png
    ├── gscpi_decomposition_plot.png
    ├── gscpi_differenced_plot.png
    ├── acf_pacf_plots.png
    ├── arima_forecast_plot.png
    ├── sarima_forecast_plot.png
    └── lstm_forecast_plot.png
```