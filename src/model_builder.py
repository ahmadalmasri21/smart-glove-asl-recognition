import tensorflow as tf
from tensorflow.keras import layers, Model, Input

def build_cnn_lstm_model(input_shape, num_classes):
    input_layer = Input(shape=input_shape, name='main_input')

    flex_input = layers.Lambda(lambda x: x[:, :, 0:5], name='flex_slice')(input_layer)
    imu_input = layers.Lambda(lambda x: x[:, :, 5:], name='imu_slice')(input_layer)

    x_flex = layers.GlobalAveragePooling1D()(flex_input)
    x_flex = layers.Dense(64, activation='relu')(x_flex)
    x_flex = layers.BatchNormalization()(x_flex)
    x_flex = layers.Dropout(0.2)(x_flex)

    x_imu = layers.Conv1D(64, 3, activation='relu', padding='same')(imu_input)
    x_imu = layers.MaxPooling1D(2)(x_imu)
    x_imu = layers.Conv1D(128, 3, activation='relu', padding='same')(x_imu)
    x_imu = layers.MaxPooling1D(2)(x_imu)
    x_imu = layers.LSTM(64)(x_imu)
    x_imu = layers.Dropout(0.3)(x_imu)

    combined = layers.Concatenate()([x_flex, x_imu])

    z = layers.Dense(128, activation='relu')(combined)
    z = layers.BatchNormalization()(z)
    z = layers.Dropout(0.3)(z)

    output_layer = layers.Dense(num_classes, activation='softmax')(z)

    model = Model(inputs=input_layer, outputs=output_layer)

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    return model