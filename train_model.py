import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import configparser
import os
import joblib

def train_model_workflow(config):
    try:
        INPUT_FILENAME = config['ModelTraining']['input_filename']
        FEATURE_COLUMNS = config['ModelTraining']['feature_columns'].split(',')
        TRAIN_TEST_SPLIT_RATIO = float(config['ModelTraining']['train_test_split_ratio'])
        LSTM_UNITS = int(config['ModelTraining']['lstm_units'])
        NUM_LSTM_LAYERS = int(config['ModelTraining']['num_lstm_layers'])
        DROPOUT_RATE = float(config['ModelTraining']['dropout_rate'])
        LSTM_ACTIVATION = config['ModelTraining']['lstm_activation']
        OPTIMIZER = config['ModelTraining']['optimizer']
        LOSS_FUNCTION = config['ModelTraining']['loss_function']
        EPOCHS = int(config['ModelTraining']['epochs'])
        BATCH_SIZE = int(config['ModelTraining']['batch_size'])
        MODEL_OUTPUT_FILENAME = config['ModelTraining']['model_output_filename']
        SCALER_OUTPUT_FILENAME = config['ModelTraining']['scaler_output_filename']
    except KeyError as e:
        print(f"Error: Kunci konfigurasi tidak ditemukan di config.ini: {e}")
        print("Pastikan bagian [ModelTraining] dan semua kunci yang diperlukan ada.")
        return
    except ValueError as e:
        print(f"Error: Kesalahan nilai dalam config.ini: {e}")
        return

    def train_lstm_model(file_path):
        df = pd.read_csv(file_path, index_col=0)
        df.index = pd.to_datetime(df.index)
        print("Kolom yang dikenali setelah membaca CSV:", df.columns)

        # Pisahkan fitur (X) dan target (y)
        # Definisikan secara eksplisit kolom fitur yang akan digunakan
        features = df[FEATURE_COLUMNS]
        target = df['target']

        # Normalisasi fitur
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_features = scaler.fit_transform(features)

        # Reshape data untuk LSTM (samples, timesteps, features)
        # Untuk prediksi 1 jam ke depan, kita bisa menggunakan 1 timestep
        X = scaled_features.reshape(scaled_features.shape[0], 1, scaled_features.shape[1])
        # Normalisasi target (harga penutupan)
        # Gunakan scaler terpisah untuk target karena kita hanya memprediksi satu nilai (harga penutupan).
        target_scaler = MinMaxScaler(feature_range=(0, 1))
        y = target_scaler.fit_transform(target.values.reshape(-1, 1))

        # Pembagian data menjadi training dan testing set
        # Penting: Untuk time series, jangan mengacak data. Gunakan data lama untuk training, data baru untuk testing.
        train_size = int(len(X) * TRAIN_TEST_SPLIT_RATIO)
        X_train, X_test = X[0:train_size], X[train_size:len(X)]
        y_train, y_test = y[0:train_size], y[train_size:len(y)]

        print(f"Ukuran X_train: {X_train.shape}, y_train: {y_train.shape}")
        print(f"Ukuran X_test: {X_test.shape}, y_test: {y_test.shape}")

        # Membangun Model LSTM
        model = Sequential()
        for i in range(NUM_LSTM_LAYERS):
            if i == NUM_LSTM_LAYERS - 1:
                # Last LSTM layer, no return_sequences
                model.add(LSTM(LSTM_UNITS, activation=LSTM_ACTIVATION, input_shape=(X_train.shape[1], X_train.shape[2])))
            else:
                # Other LSTM layers, return_sequences=True
                model.add(LSTM(LSTM_UNITS, activation=LSTM_ACTIVATION, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
            model.add(Dropout(DROPOUT_RATE))
        model.add(Dense(1)) # Output layer untuk memprediksi 1 nilai (harga)
        model.compile(optimizer=OPTIMIZER, loss=LOSS_FUNCTION) # Mean Squared Error sebagai fungsi loss

        # Melatih Model
        print("Memulai pelatihan model...")
        history = model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1, validation_data=(X_test, y_test))
        print("Pelatihan model selesai.")

        # Menyimpan model dan scaler
        model.save(MODEL_OUTPUT_FILENAME)
        joblib.dump({'scaler': scaler, 'feature_columns': FEATURE_COLUMNS, 'target_scaler': target_scaler}, SCALER_OUTPUT_FILENAME)
        print("Model dan scaler telah disimpan.")

        return model, scaler, X_test, y_test

    print(f"Memulai pelatihan model dengan data dari {INPUT_FILENAME}...")
    trained_model, trained_scaler, X_test_data, y_test_data = train_lstm_model(INPUT_FILENAME)
    print("Model siap digunakan untuk prediksi.")

if __name__ == "__main__":
    # This block allows the script to be run standalone for testing
    config = configparser.ConfigParser()
    config_file_path = 'config.ini'
    if not os.path.exists(config_file_path):
        print(f"Error: File konfigurasi '{config_file_path}' tidak ditemukan.")
        print("Pastikan Anda memiliki file config.ini di direktori yang sama.")
        exit()
    config.read(config_file_path)
    train_model_workflow(config)