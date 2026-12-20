# Customer Churn Prediction

Predicts whether a telecom customer will leave (churn), using the Telco Customer Churn dataset (7,032 customers after cleaning).

**Live app:** https://prediction-kmer4afnwmoqnxemsmumvw.streamlit.app/

## What I did
- Cleaned the data (fixed blank TotalCharges values, removed customerID)
- EDA: churn vs contract, payment method and tenure
- Trained Logistic Regression and Random Forest
- Chose the final model by recall, not accuracy
- Built a Streamlit web app and deployed it

## Results

| Model | Recall (churn) | Accuracy |
|---|---|---|
| Logistic Regression | 0.575 | 0.804 |
| Logistic Regression (balanced) | 0.797 | 0.726 |
| Random Forest (balanced) | 0.652 | 0.768 |

Final model: Logistic Regression with balanced class weights.
Reason: missing a customer who leaves costs more than a false alarm, so recall matters more than accuracy.

## Files
- `telicom_DS.ipynb`: data cleaning, EDA and model training
- `app.py`: Streamlit app
- `churn_model.pkl`, `scaler.pkl`, `columns.pkl`: saved model files
