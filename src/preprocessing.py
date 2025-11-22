import os
import pandas as pd
import numpy as np
from scipy import signal
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib

RAW_DATA_PATH = os.path.join('data', 'raw', 'ASL-Sensor-Dataglove-Dataset')
PROCESSED_DATA_PATH = os.path.join('data', 'processed')

FS = 100
WINDOW_SIZE = 150
NUM_REPETITIONS = 10
TOTAL_ROWS_EXPECTED = 1500

SENSOR_COLUMNS = [
    'flex_1', 'flex_2', 'flex_3', 'flex_4', 'flex_5',
    'ACCx_body', 'ACCy_body', 'ACCz_body',
    'GYRx', 'GYRy', 'GYRz',
    'Qw', 'Qx', 'Qy', 'Qz'
]

def apply_low_pass_filter(data, cutoff=6, fs=FS, order=4):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = signal.butter(order, normal_cutoff, btype='low', analog=False)
    return signal.filtfilt(b, a, data, axis=0)

def process_file(file_path):
    df = pd.read_csv(file_path)
    df = df[SENSOR_COLUMNS]
    if len(df) != TOTAL_ROWS_EXPECTED:
        return None

    windows = []
    for i in range(NUM_REPETITIONS):
        start_idx = i * WINDOW_SIZE
        end_idx = start_idx + WINDOW_SIZE
        window_data = df.iloc[start_idx:end_idx].values
        filtered_window = apply_low_pass_filter(window_data)
        windows.append(filtered_window)

    return np.array(windows)

def main():
    if not os.path.exists(PROCESSED_DATA_PATH):
        os.makedirs(PROCESSED_DATA_PATH)

    all_X = []
    all_y = []

    subjects = sorted(os.listdir(RAW_DATA_PATH))

    for subject in subjects:
        subject_path = os.path.join(RAW_DATA_PATH, subject)
        if not os.path.isdir(subject_path):
            continue

        for filename in os.listdir(subject_path):
            if filename.endswith(".csv"):
                file_path = os.path.join(subject_path, filename)
                label = os.path.splitext(filename)[0]
                windows = process_file(file_path)
                if windows is not None:
                    all_X.append(windows)
                    all_y.extend([label] * NUM_REPETITIONS)

    X = np.vstack(all_X)
    y = np.array(all_y)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    num_samples, time_steps, num_features = X.shape
    X_reshaped = X.reshape(-1, num_features)

    scaler = MinMaxScaler(feature_range=(0, 1))
    X_scaled = scaler.fit_transform(X_reshaped)

    X_final = X_scaled.reshape(num_samples, time_steps, num_features)

    X_train, X_test, y_train, y_test = train_test_split(
        X_final, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    np.save(os.path.join(PROCESSED_DATA_PATH, 'X_train.npy'), X_train)
    np.save(os.path.join(PROCESSED_DATA_PATH, 'X_test.npy'), X_test)
    np.save(os.path.join(PROCESSED_DATA_PATH, 'y_train.npy'), y_train)
    np.save(os.path.join(PROCESSED_DATA_PATH, 'y_test.npy'), y_test)

    joblib.dump(label_encoder, os.path.join(PROCESSED_DATA_PATH, 'label_encoder.pkl'))
    joblib.dump(scaler, os.path.join(PROCESSED_DATA_PATH, 'scaler.pkl'))

if __name__ == "__main__":
    main()