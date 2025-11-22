# Smart Glove Sign Language Recognition 

A deep learning project capable of recognizing **40 American Sign Language (ASL)** gestures with **98% accuracy**. The system processes data from a smart glove equipped with Flex Sensors and an IMU using a custom **Dual-Stream CNN-LSTM** model.

## Key Features
* **High Accuracy:** Achieved **98% Test Accuracy** (improved from an initial 73%).
* **Robustness:** Solved the ambiguity between similar static signs (like 'S' vs 'T') using Quaternion features.
* **Real-World Data:** Trained on data from 25 different subjects to ensure generalization.
* **Dual-Stream Architecture:** Simultaneously processes static hand shapes (Flex) and dynamic movements (IMU).

## Dataset Source

The dataset used in this project is the **ASL-Sensor-Dataglove-Dataset**, obtained from Figshare.

* **Download Link:** [ASL-Sensor-Dataglove-Dataset on Figshare](https://figshare.com/articles/dataset/ASL-Sensor-Dataglove-Dataset_zip/20031017?utm_source=chatgpt.com&file=35776586)
* **Details:**
    * **Subjects:** 25
    * **Classes:** 40 (26 Letters + 14 Words)
    * **Sensors:** 5 Flex Sensors, IMU(Accelerometer, Gyroscope)

## Tech Stack
* **Language:** Python
* **Deep Learning:** TensorFlow / Keras
* **Data Processing:** NumPy, Pandas, Scikit-learn
* **Visualization:** Matplotlib, Seaborn

## Project Pipeline
1.  **Preprocessing:**
    * Signal Smoothing (Low-pass filter).
    * Segmentation (Sliding windows of 150 timesteps).
    * Data Augmentation (Gaussian noise) to prevent overfitting.
2.  **Modeling:** Custom Dual-Stream architecture to handle both static and dynamic signs effectively.
3.  **Evaluation:** Confusion Matrix analysis and Live Simulation script.

## Results

| Metric | Value |
| :--- | :--- |
| **Accuracy** | 98% |
| **F1-Score** | 0.98 |
| **Loss** | 0.05 |

![Confusion Matrix](logs/confusion_matrix.png)
*(Model performance on the test set)*