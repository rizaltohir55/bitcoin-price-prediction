import pandas as pd
import configparser
import os

def preprocess_data_workflow(config):
    try:
        INPUT_FILENAME = config['DataPreprocessing']['input_filename']
        OUTPUT_FILENAME = config['DataPreprocessing']['output_filename']
        LAG_FEATURES_RANGE_STR = config['DataPreprocessing']['lag_features_range']
        MOVING_AVERAGE_WINDOWS_STR = config['DataPreprocessing']['moving_average_windows']

        # Konversi string ke list/tuple integer
        LAG_FEATURES_RANGE = tuple(map(int, LAG_FEATURES_RANGE_STR.split(',')))
        MOVING_AVERAGE_WINDOWS = list(map(int, MOVING_AVERAGE_WINDOWS_STR.split(',')))

    except KeyError as e:
        print(f"Error: Kunci konfigurasi tidak ditemukan di config.ini: {e}")
        print("Pastikan bagian [DataPreprocessing] dan semua kunci yang diperlukan ada.")
        return
    except ValueError as e:
        print(f"Error: Kesalahan nilai dalam config.ini: {e}")
        return

    def preprocess_and_engineer_features(file_path):
        df = pd.read_csv(file_path, index_col=0)
        
        # Mengatur indeks sebagai tipe datetime
        df.index = pd.to_datetime(df.index)
        
        # Pastikan kolom numerik adalah float (jika belum)
        numeric_cols = ['open', 'high', 'low', 'close']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        # --- Penanganan Missing Values ---
        # Untuk data time series, ffill (forward fill) sering digunakan
        # Jika ada missing values, ini akan mengisi dengan nilai sebelumnya yang valid.
        print(f"Missing values sebelum ffill:\n{df.isnull().sum()}")
        df.ffill(inplace=True)
        print(f"Missing values setelah ffill:\n{df.isnull().sum()}")

        # --- Feature Engineering ---
        # 1. Target Variable (Harga penutupan 1 jam ke depan)
        # Kita akan memprediksi harga 'close' di jam berikutnya.
        # Shift(-1) akan menggeser nilai ke atas, sehingga baris saat ini memiliki harga 'close' jam berikutnya.
        df['target'] = df['close'].shift(-1)

        # 2. Lagged Features (Harga penutupan dari jam-jam sebelumnya)
        # Ini membantu model memahami tren jangka pendek.
        for i in range(LAG_FEATURES_RANGE[0], LAG_FEATURES_RANGE[1]): # Lag dari config
            df[f'close_lag_{i}'] = df['close'].shift(i)

        # 3. Moving Averages (Rata-rata bergerak)
        # Indikator tren yang populer.
        for window in MOVING_AVERAGE_WINDOWS: # Window dari config
            df[f'SMA_{window}'] = df['close'].rolling(window=window).mean()

        # 4. Volatility (Perubahan harga)
        df['price_change'] = df['close'].diff()

        # 5. Relative Strength Index (RSI)
        # RSI = 100 - [100 / (1 + RS)]
        # RS = Average Gain / Average Loss
        window_rsi = 14
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window_rsi).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window_rsi).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))

        # 6. Moving Average Convergence Divergence (MACD)
        # MACD Line: (12-day EMA - 26-day EMA)
        # Signal Line: 9-day EMA of MACD Line
        # MACD Histogram: MACD Line - Signal Line
        exp1 = df['close'].ewm(span=12, adjust=False).mean()
        exp2 = df['close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = exp1 - exp2
        df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
        df['MACD_Histogram'] = df['MACD'] - df['Signal_Line']

        # 7. Bollinger Bands
        # Middle Band: 20-day SMA
        # Upper Band: Middle Band + (2 * 20-day Standard Deviation)
        # Lower Band: Middle Band - (2 * 20-day Standard Deviation)
        window_bb = 20
        df['Middle_Band'] = df['close'].rolling(window=window_bb).mean()
        df['Upper_Band'] = df['Middle_Band'] + (df['close'].rolling(window=window_bb).std() * 2)
        df['Lower_Band'] = df['Middle_Band'] - (df['close'].rolling(window=window_bb).std() * 2)

        # --- Menghapus baris dengan NaN yang dihasilkan dari shifting/rolling ---
        # Baris pertama akan memiliki NaN karena tidak ada data sebelumnya untuk lag/SMA.
        # Baris terakhir akan memiliki NaN di kolom 'target' karena tidak ada data setelahnya.
        df.dropna(inplace=True)
        
        print(f"Ukuran data setelah pra-pemrosesan dan feature engineering: {df.shape}")
        return df

    print(f"Memulai pra-pemrosesan data dari {INPUT_FILENAME}...")
    processed_df = preprocess_and_engineer_features(INPUT_FILENAME)
    
    if not processed_df.empty:
        processed_df.to_csv(OUTPUT_FILENAME, index=True) # Simpan indeks datetime
        print(f"Data yang telah diproses disimpan ke {OUTPUT_FILENAME}")
        print("5 baris pertama data yang telah diproses:")
        print(processed_df.head())
    else:
        print("Data yang diproses kosong. Periksa file input atau prosesnya.")

if __name__ == "__main__":
    # This block allows the script to be run standalone for testing
    config = configparser.ConfigParser()
    config_file_path = 'config.ini'
    if not os.path.exists(config_file_path):
        print(f"Error: File konfigurasi '{config_file_path}' tidak ditemukan.")
        print("Pastikan Anda memiliki file config.ini di direktori yang sama.")
        exit()
    config.read(config_file_path)
    preprocess_data_workflow(config)