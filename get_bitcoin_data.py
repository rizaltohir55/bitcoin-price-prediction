import pandas as pd
from twelvedata import TDClient
import configparser
import os

def get_bitcoin_data_workflow(config):
    try:
        API_KEY = config['TwelveData']['API_KEY']
        SYMBOL = config['DataCollection']['symbol']
        INTERVAL = config['DataCollection']['interval']
        OUTPUTSIZE = int(config['DataCollection']['outputsize'])
        TIMEZONE = config['DataCollection']['timezone']
        OUTPUT_FILENAME = config['DataCollection']['output_filename']
    except KeyError as e:
        print(f"Error: Konfigurasi tidak ditemukan di config.ini: {e}")
        print("Pastikan bagian [TwelveData] dan [DataCollection] serta semua kunci yang diperlukan ada.")
        return
    except ValueError as e:
        print(f"Error: Kesalahan nilai dalam config.ini: {e}")
        return

    # Inisialisasi TDClient
    td = TDClient(apikey=API_KEY)

    def get_historical_data(symbol, interval, outputsize):
        """
        Mengambil data historis dari TwelveData.
        symbol: Contoh 'BTC/USD'
        interval: Contoh '1h' (1 jam)
        outputsize: Jumlah data yang ingin diambil (contoh: 168 untuk 7 hari x 24 jam)
        """
        ts = td.time_series(
            symbol=symbol,
            interval=interval,
            outputsize=outputsize,
            timezone=TIMEZONE
        )
        
        # Mendapatkan data dan mengkonversinya ke DataFrame
        df = ts.as_pandas()
        
        # TwelveData mengembalikan data dalam urutan terbalik (terbaru di atas), kita balikkan
        df = df.iloc[::-1]
        
        # Pastikan kolom numerik adalah float
        numeric_cols = ['open', 'high', 'low', 'close']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col])
            
        return df

    print(f"Mengambil data historis {SYMBOL} dari TwelveData...")
    # Mengambil data dengan parameter dari config.ini
    btc_usd_data = get_historical_data(SYMBOL, INTERVAL, OUTPUTSIZE)
    
    if not btc_usd_data.empty:
        print(f"Berhasil mengambil {len(btc_usd_data)} baris data.")
        print("5 baris pertama data:")
        print(btc_usd_data.head())
        
        # Simpan data ke file CSV
        if 'volume' in btc_usd_data.columns:
            btc_usd_data = btc_usd_data.drop(columns=['volume'])
        btc_usd_data.to_csv(OUTPUT_FILENAME, index=True)
        print(f"Data disimpan ke {OUTPUT_FILENAME}")
    else:
        print("Gagal mengambil data atau tidak ada data yang tersedia. Periksa API Key atau batasan rate limit.")

if __name__ == "__main__":
    # This block allows the script to be run standalone for testing
    config = configparser.ConfigParser()
    config_file_path = 'config.ini'
    if not os.path.exists(config_file_path):
        print(f"Error: File konfigurasi '{config_file_path}' tidak ditemukan.")
        print("Pastikan Anda memiliki file config.ini di direktori yang sama.")
        exit()
    config.read(config_file_path)
    get_bitcoin_data_workflow(config)