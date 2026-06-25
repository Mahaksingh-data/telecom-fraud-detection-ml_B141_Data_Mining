# Telecom Fraud Detection using Data Mining & Machine Learning

This repository contains the dataset, source code, and documentation for the development of machine learning classification models to detect fraudulent activities in telecommunication networks.

---

## 📌 Project Overview
With the rapid increase in digital communication, telecommunication networks have seen a significant rise in fraudulent call traffic, leading to substantial financial losses for service providers and a decline in user trust. 

This project aims to develop, evaluate, and compare supervised machine learning classification models using data mining techniques to identify fraudulent calls based on historical user behavior and risk factors.

---

## 📂 Repository Structure
*   **[Mehak_Germany_B141_Data_Mining.ipynb](./Mehak_Germany_B141_Data_Mining.ipynb)**: The main Jupyter Notebook containing the end-to-end data mining pipeline, EDA, feature scaling, model training, and performance evaluations.
*   **[telecom_fraud_detection_dataset.csv](./telecom_fraud_detection_dataset.csv)**: Structured dataset containing call metrics and fraud indicator flags.

---

## 📊 Dataset Features
The structured dataset `telecom_fraud_detection_dataset.csv` contains the following attributes:

| Feature Name | Type | Description |
| :--- | :--- | :--- |
| `call_id` | Object (Dropped) | Unique alphanumeric call identifier (removed during preprocessing). |
| `caller_age_days` | Integer | Account age of the caller in days (main predictor feature used in modeling). |
| `calls_per_day` | Integer | Average number of calls made by the caller per day. |
| `call_duration_sec` | Integer | Duration of the current call in seconds. |
| `avg_call_duration_sec` | Float | Historical average call duration of the caller. |
| `unique_receivers_24h` | Integer | Number of unique numbers dialed by the caller in the last 24 hours. |
| `receiver_block_rate` | Float | Rate at which the receiver block list contains numbers associated with the caller. |
| `spam_reports_count` | Integer | Count of spam reports submitted against the caller. |
| `country_code_risk_score` | Float | Risk score based on the originating country code. |
| `night_call_ratio` | Float | Ratio of calls made during night hours (off-peak). |
| `sequential_dialing_score` | Float | Indicator scoring sequential dialing behavior (often associated with robocalls). |
| `graph_degree` | Integer | Degree score of the caller within the call graph network. |
| `previous_fraud_associations` | Float | Score representing historical associations with known fraud nodes. |
| `reputation_score` | Float | General credibility/reputation score of the caller's number. |
| **`fraud_label`** (Target) | Integer | Binary classification target: `0` for **Non-Fraud** (legitimate) and `1` for **Fraud**. |

---

## ⚙️ Data Mining Pipeline & Implementation

The analysis inside [Mehak_Germany_B141_Data_Mining.ipynb](./Mehak_Germany_B141_Data_Mining.ipynb) follows a structured data science workflow:

### 1. Data Preprocessing
*   **Exploration**: Verification of database dimensions, data types, null values, and duplicate rows (the dataset contains zero missing values and zero duplicate records).
*   **Feature Dropping**: The unique identifier column `call_id` is removed to avoid overfitting and keep the model behavior-focused.

### 2. Exploratory Data Analysis (EDA)
*   **Average Spam Reports**: Identifies different spam reporting patterns among fraudulent and non-fraudulent groups.
*   **Class Imbalance Assessment**: Evaluates the imbalance in the target variable (`fraud_label`).
*   **Call Duration Distribution**: Visualizes frequency distributions of call durations across classes.
*   **Risk vs. Reputation**: Scatter plot comparing `reputation_score` vs `country_code_risk_score` to identify separation boundaries.
*   **Correlation Matrix**: Heatmap displaying linear relationships between all numerical features.
*   **Average Feature Magnitudes**: Bar chart illustrating differences in feature scale.

### 3. Training & Validation Setup
*   **Train-Test Split**: The data is split into an **80% training set** and a **20% validation set** using a stratified split to maintain the class distribution.
*   **Handling Class Imbalance**: Synthetic Minority Oversampling Technique (**SMOTE**) is applied to oversample minority instances (Fraud) within the training set.
*   **Feature Scaling**: **StandardScaler** (Standardization) is applied to scale the features to zero mean and unit variance.

### 4. Classification Models
Three supervised machine learning algorithms are trained and optimized:
1.  **Logistic Regression** (baseline statistical classifier, scaled inputs).
2.  **Decision Tree Classifier** (interpretable tree-structured classifier, `max_depth=5`).
3.  **Support Vector Machine (SVM/SVC)** (non-linear classifier using RBF kernel, scaled inputs).

---

## 📈 Model Performance & Evaluation

The models were evaluated on the test set using various metrics:

| Classification Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** (Best) | **89.00%** | 92.68% | 69.67% | 79.54% | **89.23%** |
| **Support Vector Machine (SVM)** | **89.00%** | **93.13%** | **70.00%** | **79.92%** | 87.35% |
| **Logistic Regression** | 72.70% | 53.08% | 77.67% | 63.06% | 84.57% |

### Key Conclusions:
*   **Decision Tree** and **SVM** out-performed the Logistic Regression baseline by wide margins.
*   While **SVM** provides marginally higher Precision and Recall, the **Decision Tree Classifier** is recommended for production deployment due to its superior **ROC-AUC (89.23%)** score and high interpretability, which is essential for operational decision-making in telecom security.

---

## 🚀 How to Run the Notebook

### Prerequisites
Make sure you have python installed along with the required libraries. You can install them by running:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
```

### Execution Steps
1.  Clone this repository or navigate to the project directory.
2.  Launch Jupyter Notebook or JupyterLab:
    ```bash
    jupyter notebook
    ```
3.  Open the [Mehak_Germany_B141_Data_Mining.ipynb](./Mehak_Germany_B141_Data_Mining.ipynb) file.
4.  Ensure that the dataset file `telecom_fraud_detection_dataset.csv` is present in the same directory.
5.  Run all cells sequentially to view the analysis, visualizations, and model outputs.
