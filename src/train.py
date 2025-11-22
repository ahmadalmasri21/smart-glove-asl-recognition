import os
import numpy as np
import tensorflow as tf
from model_builder import build_cnn_lstm_model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, TensorBoard, ReduceLROnPlateau
import datetime

PROCESSED_DATA_PATH = os.path.join("data", "processed")
MODELS_PATH = "models"
LOGS_PATH = "logs"


def load_data():
    X_train = np.load(os.path.join(PROCESSED_DATA_PATH, "X_train.npy"))
    y_train = np.load(os.path.join(PROCESSED_DATA_PATH, "y_train.npy"))
    X_test = np.load(os.path.join(PROCESSED_DATA_PATH, "X_test.npy"))
    y_test = np.load(os.path.join(PROCESSED_DATA_PATH, "y_test.npy"))
    return X_train, y_train, X_test, y_test


def augment_data(X, y, noise_level=0.02):
    noise = np.random.normal(0, noise_level, X.shape)
    X_noisy = np.clip(X + noise, 0, 1)
    X_aug = np.concatenate((X, X_noisy), axis=0)
    y_aug = np.concatenate((y, y), axis=0)
    return X_aug, y_aug


def main():
    gpus = tf.config.list_physical_devices("GPU")
    print(f"GPUs: {gpus}" if gpus else "Running on CPU")

    X_train, y_train, X_test, y_test = load_data()

    X_train, y_train = augment_data(X_train, y_train, noise_level=0.03)
    indices = np.arange(X_train.shape[0])
    np.random.shuffle(indices)
    X_train, y_train = X_train[indices], y_train[indices]

    input_shape = (X_train.shape[1], X_train.shape[2])
    num_classes = len(np.unique(y_train))

    model = build_cnn_lstm_model(input_shape, num_classes)
    model.summary()

    os.makedirs(MODELS_PATH, exist_ok=True)
    os.makedirs(LOGS_PATH, exist_ok=True)

    checkpoint = ModelCheckpoint(
        os.path.join(MODELS_PATH, "best_model.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1,
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-5,
        verbose=1,
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=12,
        restore_best_weights=True,
    )

    log_dir = os.path.join(
        LOGS_PATH, datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)

    model.fit(
        X_train,
        y_train,
        epochs=60,
        batch_size=64,
        validation_data=(X_test, y_test),
        callbacks=[checkpoint, early_stopping, tensorboard_callback, reduce_lr],
    )

    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Test Accuracy: {accuracy * 100:.2f}%")


if __name__ == "__main__":
    main()