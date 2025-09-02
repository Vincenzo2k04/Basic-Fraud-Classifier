# 🏦 Online Payments Fraud Detection

## 📝 Overview

This repository contains a Jupyter Notebook that details the development of a machine learning model to **detect fraudulent online payment transactions**. The project leverages a large transactional dataset to train and evaluate several classification algorithms, ultimately selecting a finely-tuned **Random Forest Classifier** as the optimal solution due to its high accuracy and exceptional recall for identifying fraud.

The notebook provides an end-to-end workflow, including:
* In-depth Exploratory Data Analysis (EDA)
* Data preprocessing and feature engineering
* A comparative analysis of Logistic Regression, Random Forest, and XGBoost models
* Model hyperparameter tuning and interpretation of results
* Actionable business recommendations for fraud prevention

---

## 📊 Dataset

The dataset used for this analysis is a synthetic dataset of online transactions from Kaggle, simulating mobile money transfers. It is approximately **400MB** in size. Due to GitHub's file size limitations, the raw data file (`Fraud.csv`) has not been uploaded to this repository.

To provide a clear understanding of the data's structure, a detailed **data dictionary** has been included below.

### Data Dictionary

| Feature          | Description                                                                                             | Data Type |
| ---------------- | ------------------------------------------------------------------------------------------------------- | --------- |
| **step** | Maps a unit of time in the real world. In this case, 1 step is 1 hour of time.                           | `int64`   |
| **type** | Type of transaction: CASH-IN, CASH-OUT, DEBIT, PAYMENT, and TRANSFER.                                   | `object`  |
| **amount** | The amount of the transaction in local currency.                                                        | `float64` |
| **nameOrig** | Customer who initiated the transaction.                                                                 | `object`  |
| **oldbalanceOrg**| Initial balance before the transaction for the originator.                                              | `float64` |
| **newbalanceOrig**| New balance after the transaction for the originator.                                                     | `float64` |
| **nameDest** | Customer who is the recipient of the transaction.                                                       | `object`  |
| **oldbalanceDest**| Initial balance before the transaction for the recipient.                                               | `float64` |
| **newbalanceDest**| New balance after the transaction for the recipient.                                                      | `float64` |
| **isFraud** | This is the transactions made by the fraudulent agents. **This is the target variable.** | `int64`   |
| **isFlaggedFraud**| An internal business flag for potentially fraudulent transactions.                                      | `int64`   |

You can download the original dataset from [Kaggle: Synthetic Financial Datasets For Fraud Detection](https://www.kaggle.com/datasets/ealaxi/paysim1).

---

## 🛠️ Project Workflow

The analysis in the `fraud.ipynb` notebook follows these key steps:

1.  **Data Loading & Initial Analysis**: The notebook begins by loading the dataset and performing an initial assessment of its structure, data types, and size.

2.  **Handling Class Imbalance**: The original dataset is highly imbalanced (~0.13% fraud cases). **Undersampling** was employed to create a balanced training dataset, ensuring the model could learn the characteristics of the minority (fraud) class effectively.

3.  **Data Preprocessing**:
    * **Feature Selection**: Dropped non-predictive columns like `nameOrig`, `nameDest`, and the potentially leaky `isFlaggedFraud` feature.
    * **Outlier Analysis**: A key hypothesis was that outliers represent valid fraudulent activity. This was tested by training models both with and without outliers. The results confirmed that keeping outliers improved model performance, so they were retained.
    * **Data Scaling**: Utilized `RobustScaler` to normalize numerical features, which is effective for datasets containing outliers.

4.  **Model Development & Evaluation**:
    * **Algorithm Comparison**: Trained and evaluated three different models:
        * Logistic Regression (as a baseline)
        * Random Forest Classifier
        * XGBoost Classifier
    * **Performance Metrics**: The primary evaluation metric was **Recall** on the "Fraud" class, as minimizing false negatives (missed fraud) is the top priority. Accuracy and F1-Score were also considered.

5.  **Model Tuning & Interpretation**:
    * The **Random Forest Classifier** was the top-performing model, achieving nearly perfect recall.
    * The model was further tuned (e.g., `n_estimators=2000`, `max_depth=20`) to create a robust final version, which was then saved using `joblib`.
    * Analyzed **feature importances** to identify the key drivers of fraud.

---

## 💻 Tech Stack

* **Language**: Python
* **Libraries**:
    * Pandas & NumPy for data manipulation
    * Scikit-learn for modeling and preprocessing
    * XGBoost for the gradient boosting model
    * Matplotlib & Seaborn for data visualization
    * Joblib for saving the trained model

---

## 🚀 Getting Started

To run this analysis on your local machine, please follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/](https://github.com/)[your-username]/[your-repo-name].git
    cd [your-repo-name]
    ```

2.  **Set up a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install dependencies:**
    ```bash
    pip install pandas numpy scikit-learn xgboost matplotlib seaborn joblib jupyter
    ```

4.  **Download the Dataset**:
    * Download `Fraud.csv` from the [Kaggle link](https://www.kaggle.com/datasets/ealaxi/paysim1) provided above.
    * Place the `Fraud.csv` file in the root directory of the project. *Note: You may need to update the file path in the notebook to load the data correctly.*

5.  **Launch Jupyter and run the notebook:**
    ```bash
    jupyter notebook fraud.ipynb
    ```

---

## 📈 Results & Key Findings

The final tuned **Random Forest model** demonstrated outstanding performance on the test set:

* **Accuracy**: **99.15%**
* **Fraud Recall**: **1.00** (Correctly identified 1661 out of 1664 fraudulent transactions)
* **Fraud F1-Score**: **0.99**

### Key Factors for Predicting Fraud

The most significant predictors of a fraudulent transaction were identified as:
1.  **`oldbalanceOrg`**: The originator's balance before the transaction. This was the most influential feature, suggesting that fraudulent transactions often aim to empty an account.
2.  **`newbalanceDest`**: The recipient's new balance.
3.  **`amount`**: The value of the transaction.

These findings strongly suggest that fraudulent activity is closely linked to transactions that significantly alter the originator's account balance, especially in `CASH_OUT` and `TRANSFER` types.

---