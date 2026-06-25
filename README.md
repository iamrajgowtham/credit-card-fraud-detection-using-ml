# Credit Card Fraud Detection using Machine Learning

This project implements a machine learning solution to accurately detect fraudulent credit card transactions. Utilizing historical transaction data, the model analyzes patterns to effectively distinguish between normal and fraudulent activities. This allows financial institutions to identify suspicious behaviors early, mitigating financial losses and risks.

## Project Overview

In credit card transaction datasets, fraudulent activities represent a tiny fraction of the total transactions. This severe class imbalance presents significant challenges:
* **Imbalanced Dataset:** Fraud cases account for roughly ~0.02% of all transactions.
* **High Precision Requirement:** Minimizing false positives to ensure legitimate user transactions are not incorrectly declined.
* **High Recall Requirement:** Maximizing the detection of actual fraud cases to lower financial damage.

This project addresses these challenges by employing an exploratory data analysis workflow alongside a powerful **Random Forest Classifier** to maximize evaluation stability across unbalanced data.

---

## Dataset Description

The project utilizes a dataset containing **284,807 transactions** with 31 distinct features:
* `Time`: Number of seconds elapsed between the transaction and the first transaction in the dataset.
* `V1 - V28`: Principal components obtained using PCA to protect user privacy and sensitive transaction information.
* `Amount`: The transaction amount.
* `Class`: The target label, where `0` indicates a valid transaction and `1` indicates a fraudulent transaction.

---

## Technical Framework & Libraries

The implementation relies on Python and the following core data science libraries:
* **Data Analysis:** `pandas`, `numpy`
* **Data Visualization:** `matplotlib`, `seaborn`
* **Machine Learning:** `scikit-learn`

---

## Implementation Pipeline

The pipeline follows a step-by-step approach detailed below:

### 1. Exploratory Data Analysis & Feature Exploration
* Analyzing class distributions reveals a stark disproportion (e.g., ~492 fraud cases vs. ~284,315 valid cases).
* Evaluating transaction amounts indicates that fraudulent transactions often have a higher average value than valid transactions.
* A correlation matrix heatmap identifies interactions between individual `V` components and transaction amounts.

### 2. Data Preprocessing & Splitting
* Features (`X`) and target class labels (`Y`) are separated.
* Data is converted into optimized NumPy arrays.
* The dataset is partitioned using an 80/20 train-test split sequence with a set `random_state` for reproducibility.

### 3. Model Architecture
* A **Random Forest Classifier** is initialized and trained on the training subset.
* Predictions are produced on the testing subset to evaluate its generalized performance.

### 4. Metrics & Evaluation
Standard metrics like overall accuracy are deceptive on highly imbalanced targets. Therefore, performance is thoroughly validated across several robust metrics alongside a visualized Confusion Matrix:
* **Precision**
* **Recall**
* **F1-Score**
* **Matthews Correlation Coefficient (MCC)**

---

## Installation & Setup

1. Clone this repository:
   ```bash
   git clone [https://github.com/your-username/credit-card-fraud-detection.git](https://github.com/your-username/credit-card-fraud-detection.git)
   cd credit-card-fraud-detection
