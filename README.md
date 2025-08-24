# Bitcoin Price Prediction with LSTM

This project implements a Long Short-Term Memory (LSTM) neural network to predict Bitcoin prices. It provides a streamlined workflow for data collection, preprocessing, model training, and real-time prediction, all managed through a central `main.py` script.

## Table of Contents
- [Features](#features)
- [Installation](#installation)
- [Configuration (`config.ini`)](#configuration-configini)
- [Usage (`main.py`)](#usage-mainpy)
- [Example Workflow](#example-workflow)

## Features
- **Automated Data Collection:** Fetches historical Bitcoin price data.
- **Data Preprocessing:** Scales and engineers features for model input.
- **LSTM Model Training:** Trains a deep learning model for price prediction.
- **Real-time Prediction:** Continuously predicts Bitcoin prices.
- **Centralized Configuration:** All parameters are managed in `config.ini`.
- **Streamlined Workflow:** `main.py` orchestrates all project steps.

## Installation

1.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    # On Windows:
    .venv\Scripts\activate
    # On macOS/Linux:
    source venv/bin/activate
    ```

2.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Configuration (`config.ini`)

All configurable parameters for data collection, preprocessing, model training, and real-time prediction are managed in `config.ini`.

**Important:** You **must** review and adjust this file according to your needs, especially the `API_KEY` under the `[TwelveData]` section to fetch historical data.

## Usage (`main.py`)

The `main.py` script is the central entry point for running different parts of the Bitcoin price prediction pipeline.

**General Usage:**
```bash
python main.py <action>
```

**Available Actions:**

*   `get_data`: Fetches historical Bitcoin price data from TwelveData and saves it to `btc_usd_1h_data.csv`.
    ```bash
    python main.py get_data
    ```

*   `preprocess`: Preprocesses the raw Bitcoin price data, including scaling and feature engineering. It generates `processed_btc_usd_1h_data.csv` and `scaler.pkl`.
    ```bash
    python main.py preprocess
    ```

*   `train`: Trains the LSTM model using the preprocessed data. It saves the trained model to `bitcoin_price_lstm_model.keras` and the scaler to `scaler.pkl`.
    ```bash
    python main.py train
    ```

*   `predict`: Uses the trained LSTM model to make real-time Bitcoin price predictions. This will run continuously until manually stopped (e.g., by pressing `Ctrl+C`).
    ```bash
    python main.py predict
    ```

*   `all`: Runs the entire workflow sequentially: `get_data`, `preprocess`, and `train`. This action does **NOT** include `predict` as it's a continuous process.
    ```bash
    python main.py all
    ```

## Example Workflow:

1.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
2.  **Configure your API Key:** Open `config.ini` and add your TwelveData API key.
3.  **Run the full data processing and training pipeline:**
    ```bash
    python main.py all
    ```
4.  **Start real-time predictions:**
    ```bash
    python main.py predict
    ```
    *(Press `Ctrl+C` to stop the prediction process.)*
