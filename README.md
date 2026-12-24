# 🚀 NASA Spacecraft Anomaly Detection using LSTM

An LSTM-based time-series anomaly detection system that learns normal spacecraft telemetry patterns and identifies unusual sensor behaviour using prediction errors and dynamic thresholding.

## 📌 Project Overview

Spacecraft continuously generate telemetry data through onboard sensors. Unexpected deviations in these readings can indicate potential system malfunctions or abnormal operating conditions.

This project uses a **Long Short-Term Memory (LSTM)** neural network to learn patterns from historical telemetry data, predict future sensor readings, and identify anomalies when actual readings significantly differ from predicted values.

## 🎯 Objectives

- Understand and model normal spacecraft sensor behaviour.
- Predict future telemetry readings using an LSTM network.
- Calculate prediction errors to identify unusual behaviour.
- Apply Exponential Weighted Moving Average (EWMA) to smooth prediction errors.
- Implement dynamic thresholding to detect anomalies.
- Group consecutive anomaly points into anomaly sequences.
- Prune weaker anomaly sequences to reduce false positives.
- Evaluate detection performance using Precision and Recall.

## 📊 Dataset

**NASA SMAP and MSL Anomaly Detection Dataset**

The project uses the NASA telemetry anomaly detection dataset containing:

- SMAP: Soil Moisture Active Passive satellite telemetry.
- MSL: Mars Science Laboratory (Curiosity rover) telemetry.
- Training and testing time-series data.
- Ground-truth anomaly labels and anomaly sequences.

The implementation currently uses the **T-1 telemetry channel** and its first sensor feature.

Dataset source: [NASA Anomaly Detection Dataset](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl)

## 🧠 Methodology

### 1. Data Preprocessing
- Load telemetry data using NumPy.
- Extract the selected sensor feature.
- Divide the time series into sliding windows.
- Use the previous 50 time steps to predict the next sensor reading.

### 2. LSTM Model

A PyTorch-based LSTM model learns temporal dependencies in spacecraft sensor readings.

**Architecture:**
- Input size: 1
- Hidden size: 64
- LSTM layers: 1
- Output: 1 predicted sensor value
- Loss function: Mean Squared Error (MSE)
- Optimizer: Adam
- Learning rate: 0.001
- Training epochs: 500

### 3. Prediction Error Calculation

The difference between actual and predicted sensor readings is calculated:

\[
Error_t = |Actual_t-Predicted_t|
\]

Higher prediction errors indicate potentially unusual sensor behaviour.

### 4. EWMA Smoothing

Exponential Weighted Moving Average is applied to smooth prediction errors and reduce short-term fluctuations.

Smoothing window: 30.

### 5. Dynamic Thresholding

A dynamic threshold is calculated using the mean and standard deviation of smoothed prediction errors.

Candidate thresholds are evaluated using different Z-scores:

\[
Threshold = \mu + z\sigma
\]

The implementation selects a threshold using reductions in mean and standard deviation while penalizing excessive anomaly flags.

### 6. Anomaly Sequence Detection

Consecutive points exceeding the threshold are grouped into anomaly sequences.

### 7. Sequence Pruning

A pruning mechanism compares the peak error of detected sequences and removes weaker sequences that do not meet the minimum relative peak difference.

This helps reduce potential false-positive detections.

### 8. Evaluation

Predicted anomaly sequences are compared with NASA's ground-truth anomaly intervals using sequence overlap.

Evaluation metrics:

- True Positives (TP)
- False Positives (FP)
- False Negatives (FN)
- Precision
- Recall

## 🛠️ Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- LSTM (Deep Learning)
- Time-Series Analysis
- EWMA
- Anomaly Detection

## 📁 Project Structure

```text
spacecraft-anomaly-detection-lstm/
│
├── Project_nasa.ipynb
├── README.md
└── dataset/
    ├── train/
    ├── test/
    └── labeled_anomalies.csv
```

## ⚙️ Installation and Execution

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/spacecraft-anomaly-detection-lstm.git
```

Navigate into the project:

```bash
cd spacecraft-anomaly-detection-lstm
```

Install dependencies:

```bash
pip install numpy pandas matplotlib torch kaggle
```

Configure Kaggle API credentials to download the dataset.

Run the Jupyter Notebook:

```bash
jupyter notebook Project_nasa.ipynb
```

Execute the notebook cells sequentially.

## 📈 Expected Results

The project produces visualizations showing:

1. Original spacecraft telemetry readings.
2. Actual versus predicted sensor values.
3. Raw and EWMA-smoothed prediction errors.
4. Dynamic anomaly threshold.
5. Detected anomaly points.
6. Pruned anomaly sequences compared with ground-truth anomalies.

The final evaluation reports Precision and Recall based on anomaly-sequence overlap.

## 🔬 Future Improvements

- Experiment with multiple spacecraft telemetry channels.
- Extend the model to multivariate sensor inputs.
- Optimize threshold selection and pruning strategies.
- Compare LSTM with GRU, Autoencoders and Transformer-based models.
- Evaluate performance across different anomaly types.
- Improve detection of subtle anomalies while reducing false positives.

## 👨‍💻 Author

**Aditya Raj**

B.Tech Computer Science and Engineering

GitHub: [ADITYARAJ716](https://github.com/ADITYARAJ716)

---

*This project explores deep learning-based time-series forecasting and anomaly detection for spacecraft telemetry monitoring using NASA's SMAP and MSL datasets.*
