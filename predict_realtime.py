import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
import joblib
import time
from twelvedata import TDClient
import configparser
import os

def predict_realtime_workflow(config):
    try:
        API_KEY = config['TwelveData']['API_KEY']
        SYMBOL = config['DataCollection']['symbol']
        INTERVAL = config['DataCollection']['interval']
        TIMEZONE = config['DataCollection']['timezone']
        PROCESSED_DATA_FILENAME = config['DataPreprocessing']['output_filename']
        LAG_FEATURES_RANGE_STR = config['DataPreprocessing']['lag_features_range']
        MOVING_AVERAGE_WINDOWS_STR = config['DataPreprocessing']['moving_average_windows']
        MODEL_FILENAME = config['ModelTraining']['model_output_filename']
        SCALER_FILENAME = config['ModelTraining']['scaler_output_filename']
        PREDICTION_INTERVAL_SECONDS = int(config['RealtimePrediction']['prediction_interval_seconds'])

        LAG_FEATURES_RANGE = tuple(map(int, LAG_FEATURES_RANGE_STR.split(',')))
        MOVING_AVERAGE_WINDOWS = list(map(int, MOVING_AVERAGE_WINDOWS_STR.split(',')))

    except KeyError as e:
        print(f"Error: Kunci konfigurasi tidak ditemukan di config.ini: {e}")
        print("Pastikan semua bagian dan kunci yang diperlukan ada.")
        return
    except ValueError as e:
        print(f"Error: Kesalahan nilai dalam config.ini: {e}")
        return

    # Inisialisasi TDClient
    td = TDClient(apikey=API_KEY)

    def get_latest_data(symbol, interval):
        """
        Mengambil data terbaru dari TwelveData.
        symbol: Contoh 'BTC/USD'
        interval: Contoh '1h' (1 jam)
        """
        ts = td.time_series(
            symbol=symbol,
            interval=interval,
            outputsize=1, # Hanya ambil 1 data terbaru
            timezone=TIMEZONE
        )
        df = ts.as_pandas()
        if not df.empty:
            # TwelveData mengembalikan data dalam urutan terbalik (terbaru di atas), kita balikkan
            df = df.iloc[::-1]
            numeric_cols = ['open', 'high', 'low', 'close']
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col])
            if 'volume' in df.columns:
                df = df.drop(columns=['volume'])
            return df.iloc[0] # Ambil baris pertama (terbaru)
        return None

    def preprocess_single_data_point(latest_data, historical_df):
        """
        Melakukan pra-pemrosesan pada satu titik data terbaru.
        Membutuhkan data historis untuk menghitung fitur seperti SMA dan lag.
        """
        # Gabungkan data terbaru dengan data historis untuk perhitungan fitur
        combined_df = pd.concat([historical_df, pd.DataFrame([latest_data])])
        combined_df.index = pd.to_datetime(combined_df.index)

        # Pastikan kolom numerik adalah float
        numeric_cols = ['open', 'high', 'low', 'close']
        for col in numeric_cols:
            if col in combined_df.columns:
                combined_df[col] = pd.to_numeric(combined_df[col], errors='coerce')

        # Feature Engineering (sama seperti di preprocess_data.py)
        # Lagged Features
        for i in range(LAG_FEATURES_RANGE[0], LAG_FEATURES_RANGE[1]):
            combined_df[f'close_lag_{i}'] = combined_df['close'].shift(i)

        # Moving Averages
        for window in MOVING_AVERAGE_WINDOWS:
            combined_df[f'SMA_{window}'] = combined_df['close'].rolling(window=window).mean()

        # Volatility
        combined_df['price_change'] = combined_df['close'].diff()

        # 5. Relative Strength Index (RSI)
        window_rsi = 14
        delta = combined_df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window_rsi).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window_rsi).mean()
        rs = gain / loss
        combined_df['RSI'] = 100 - (100 / (1 + rs))

        # 6. Moving Average Convergence Divergence (MACD)
        exp1 = combined_df['close'].ewm(span=12, adjust=False).mean()
        exp2 = combined_df['close'].ewm(span=26, adjust=False).mean()
        combined_df['MACD'] = exp1 - exp2
        combined_df['Signal_Line'] = combined_df['MACD'].ewm(span=9, adjust=False).mean()
        combined_df['MACD_Histogram'] = combined_df['MACD'] - combined_df['Signal_Line']

        # 7. Bollinger Bands
        window_bb = 20
        combined_df['Middle_Band'] = combined_df['close'].rolling(window=window_bb).mean()
        combined_df['Upper_Band'] = combined_df['Middle_Band'] + (combined_df['close'].rolling(window=window_bb).std() * 2)
        combined_df['Lower_Band'] = combined_df['Middle_Band'] - (combined_df['close'].rolling(window=window_bb).std() * 2)

        # Ambil baris terakhir yang merupakan data terbaru dengan fitur yang sudah dihitung
        processed_latest_data = combined_df.iloc[-1]
        return processed_latest_data

    print("Memuat model dan scaler...")
    model = load_model(MODEL_FILENAME)
    scaler_data = joblib.load(SCALER_FILENAME)
    scaler = scaler_data['scaler']
    feature_columns = scaler_data['feature_columns']
    target_scaler = scaler_data['target_scaler']
    print("Model dan scaler berhasil dimuat.")

    # Muat data historis yang sudah diproses untuk membantu perhitungan fitur
    # Ini penting karena fitur seperti SMA dan lag membutuhkan data sebelumnya
    try:
        historical_df = pd.read_csv(PROCESSED_DATA_FILENAME, index_col=0)
        historical_df.index = pd.to_datetime(historical_df.index)
        # Hanya ambil kolom yang relevan untuk perhitungan fitur
        historical_df = historical_df[['open', 'high', 'low', 'close']]
        print(f"Berhasil memuat {len(historical_df)} baris data historis.")
    except FileNotFoundError:
        print(f"Error: {PROCESSED_DATA_FILENAME} tidak ditemukan. Pastikan Anda sudah menjalankan preprocess_data.py.")
        return

    while True:
        print("\n--- Mengambil data terbaru ---")
        latest_raw_data = get_latest_data(SYMBOL, INTERVAL)

        if latest_raw_data is not None:
            print(f"Data terbaru: {latest_raw_data['close']}")
            
            # Pra-pemrosesan data terbaru
            processed_single_data = preprocess_single_data_point(latest_raw_data, historical_df)
            
            # Pastikan hanya kolom fitur yang ada dan dalam urutan yang benar
            input_features = processed_single_data[feature_columns].values.reshape(1, -1)
            
            # Skala fitur
            scaled_input_features = scaler.transform(input_features)
            
            # Reshape untuk LSTM (samples, timesteps, features)
            X_predict = scaled_input_features.reshape(1, 1, len(feature_columns))
            
            # Melakukan prediksi
            predicted_price = model.predict(X_predict)[0][0]
            
            # Inverse transform the predicted price using the target_scaler
            unscaled_predicted_price = target_scaler.inverse_transform(predicted_price.reshape(-1, 1))[0][0]
            
            print(f"Prediksi harga Bitcoin 1 jam ke depan: {unscaled_predicted_price:.2f} USD")
            
            # Tambahkan data terbaru ke historical_df untuk perhitungan fitur berikutnya
            # Ini penting agar fitur seperti SMA dan lag selalu dihitung berdasarkan data terbaru
            historical_df = pd.concat([historical_df, pd.DataFrame([latest_raw_data])])
            # Hapus baris terlama jika historical_df terlalu besar (opsional, untuk efisiensi memori)
            # historical_df = historical_df.tail(200) # Contoh: simpan 200 data terakhir
            
        else:
            print("Gagal mengambil data terbaru. Mencoba lagi dalam 60 detik.")

        time.sleep(PREDICTION_INTERVAL_SECONDS) # Tunggu sesuai konfigurasi sebelum mengambil data lagi

if __name__ == "__main__":
    # This block allows the script to be run standalone for testing
    config = configparser.ConfigParser()
    config_file_path = 'config.ini'
    if not os.path.exists(config_file_path):
        print(f"Error: File konfigurasi '{config_file_path}' tidak ditemukan.")
        print("Pastikan Anda memiliki file config.ini di direktori yang sama.")
        exit()
    config.read(config_file_path)
    predict_realtime_workflow(config)