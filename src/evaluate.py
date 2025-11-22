import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import confusion_matrix, classification_report

PROCESSED_DATA_PATH = os.path.join('data', 'processed')
MODELS_PATH = 'models'
BEST_MODEL_PATH = os.path.join(MODELS_PATH, 'best_model.keras')
LABEL_ENCODER_PATH = os.path.join(PROCESSED_DATA_PATH, 'label_encoder.pkl')

def main():
    print("Loading data and model...")
    
    if not os.path.exists(BEST_MODEL_PATH):
        print("Error: No model found. Run training first.")
        return

    X_test = np.load(os.path.join(PROCESSED_DATA_PATH, 'X_test.npy'))
    y_test = np.load(os.path.join(PROCESSED_DATA_PATH, 'y_test.npy'))
    
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    class_names = label_encoder.classes_
    
    model = tf.keras.models.load_model(BEST_MODEL_PATH, safe_mode=False)

    print("Predicting...")
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(20, 18))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)

    plt.title('Confusion Matrix', fontsize=20)
    plt.xlabel('Predicted Label', fontsize=15)
    plt.ylabel('True Label', fontsize=15)
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if not os.path.exists('logs'):
        os.makedirs('logs')
    plot_path = os.path.join('logs', 'confusion_matrix.png')
    plt.savefig(plot_path)
    print(f"\nConfusion Matrix saved to: {plot_path}")
    
    plt.show()

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))

if __name__ == "__main__":
    main()