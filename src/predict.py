import os
import numpy as np
import tensorflow as tf
import joblib
import random

PROCESSED_DATA_PATH = os.path.join('data', 'processed')
MODELS_PATH = 'models'
BEST_MODEL_PATH = os.path.join(MODELS_PATH, 'best_model.keras')
LABEL_ENCODER_PATH = os.path.join(PROCESSED_DATA_PATH, 'label_encoder.pkl')

def load_artifacts():
    print("Loading model and artifacts...")
    
    model = tf.keras.models.load_model(BEST_MODEL_PATH, safe_mode=False)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    
    X_test = np.load(os.path.join(PROCESSED_DATA_PATH, 'X_test.npy'))
    y_test = np.load(os.path.join(PROCESSED_DATA_PATH, 'y_test.npy'))
    
    return model, label_encoder, X_test, y_test

def predict_sample(model, label_encoder, sample_data):
    sample_data = np.expand_dims(sample_data, axis=0)
    
    prediction_probs = model.predict(sample_data, verbose=0)
    predicted_class_index = np.argmax(prediction_probs)
    confidence = np.max(prediction_probs)
    
    predicted_label = label_encoder.inverse_transform([predicted_class_index])[0]
    
    return predicted_label, confidence

def main():
    model, label_encoder, X_test, y_test = load_artifacts()
    
    print("\n--- Starting Live Simulation (Press Ctrl+C to stop) ---\n")
    
    try:
        while True:
            input("Press Enter to pick a random gesture...")
            
            idx = random.randint(0, len(X_test) - 1)
            sample_data = X_test[idx]
            true_label_idx = y_test[idx]
            true_label = label_encoder.inverse_transform([true_label_idx])[0]
            
            predicted_label, confidence = predict_sample(model, label_encoder, sample_data)
            
            print("-" * 30)
            print(f"True Gesture:      {true_label}")
            print(f"Model Prediction:  {predicted_label}")
            print(f"Confidence:        {confidence * 100:.2f}%")
            
            if true_label == predicted_label:
                print("CORRECT")
            else:
                print("WRONG")
            print("-" * 30)

    except KeyboardInterrupt:
        print("\nSimulation stopped.")

if __name__ == "__main__":
    main()