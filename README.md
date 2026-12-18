# Beneficiary Credit Scoring

A deep learning project for predicting beneficiary credit scores and detecting fraud using Artificial Neural Networks (ANN) on structured financial data (`20,000` records), deployed with a web interface.

## Repository Structure

| File | Description |
| :--- | :--- |
| `Benefiaciary_Credit_Scoring.ipynb` | Google Colab notebook for data preprocessing, training, and evaluation |
| `beneficiary_credit_20k (1).csv` | Structured financial dataset (20,000 records, 22 features) |
| `ann_credit_score.h5` | Trained Keras ANN model for credit score prediction |
| `credit_scaler.save` | Saved feature scaler for credit scoring input preprocessing |
| `fraud_ann_model.h5` | Trained Keras ANN model for fraud detection |
| `fraud_scaler.save` | Saved feature scaler for fraud detection input preprocessing |
| `app.py` | Application script for running predictions |
| `streamlit_app.py` | Streamlit web app for interactive credit score & fraud checking |
| `requirements.txt` | Python dependencies |

## Dataset

* **Records:** 20,000 beneficiary entries
* **Features:** 22 attributes including `annual_income`, `joint_income`, `business_income`, `property_value`, `loan_amount`, `beneficiary_count`, `repayment_score`, `age`, `id_verified`, and `document_validity`
* **Preprocessing:** Missing value imputation, one-hot encoding, z-score standardization, and an 80/20 train-test split

## Models & Results

Four TensorFlow/Keras ANN architectures were evaluated on the credit scoring regression task:

| Model | RMSE | R² |
| :--- | :---: | :---: |
| Base Improved ANN | 29.2109 | 0.9150 |
| **Residual ANN (Best)** | **29.1533** | **0.9154** |
| Autoencoder + ANN | 29.4827 | 0.9134 |
| 1D CNN + ANN Hybrid | 32.8422 | 0.8926 |

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch the Streamlit app:**
   ```bash
   streamlit run streamlit_app.py
   ```

## Tech Stack

* **Language:** Python
* **Deep Learning:** TensorFlow / Keras
* **Web App:** Streamlit
* **Data & ML:** Pandas, NumPy, Scikit-learn, Matplotlib

## Research Paper

This repository supports the IEEE paper: *"Comparative Analysis of Artificial Neural Network Architectures for Credit Scoring Using Structured Financial Data."*
