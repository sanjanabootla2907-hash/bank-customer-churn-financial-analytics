# Predictive Modeling and Risk Scoring for Bank Customer Churn
## Financial Analyst / Banking Risk Project

### Project purpose
Predict customer churn probability, prioritize retention activity, and estimate the financial contribution potentially at risk. The project combines a reproducible ML pipeline with a Streamlit dashboard.

> **Data note:** `data/sample_bank_churn_synthetic.csv` is synthetic demonstration data. It is not sourced from a bank and must not be represented as real customer data. Replace it with the authorized project dataset for final academic results.

### Dataset schema
Required columns: `CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary, Exited`.
Optional columns: `CustomerId, Surname`. Target `Exited`: 1 = churned, 0 = retained.

### Setup
1. Install Python 3.10 or newer.
2. Extract the ZIP and open a terminal in this folder.
3. Create/activate a virtual environment (recommended).
4. Install packages:
   ```bash
   pip install -r requirements.txt
   ```
5. Train models:
   ```bash
   python train_model.py --data data/sample_bank_churn_synthetic.csv
   ```
6. Launch dashboard:
   ```bash
   streamlit run app.py
   ```
7. To use your actual dataset, upload its CSV in the dashboard or run:
   ```bash
   python train_model.py --data data/your_bank_dataset.csv
   ```

### Methodology
- Validate required fields and target.
- Drop direct identifiers (`CustomerId`, `Surname`) from model inputs.
- Median-impute and standardize numeric features; mode-impute and one-hot encode categorical features.
- Engineer balance/salary ratio, product density, engagement-product interaction and age-tenure interaction.
- Use stratified 80/20 holdout split.
- Compare Logistic Regression, Decision Tree, Random Forest and Gradient Boosting.
- Report accuracy, precision, recall, F1 and ROC-AUC.
- Select best model by holdout ROC-AUC and save it under `models/`.

### Financial analyst interpretation
- Churn probability is a model estimate, not a certainty.
- Expected annual contribution at risk is approximated by sum(probability × annual contribution).
- Estimated protected contribution is expected churn probability × campaign save rate × annual contribution.
- Net campaign value = estimated protected contribution − campaign cost.
- Replace default dashboard assumptions with validated bank-specific contribution, save-rate and campaign-cost data. Avoid treating account balance as revenue.

### Limitations and governance
- Synthetic data is for demonstration; performance on it does not establish real-world effectiveness.
- The default 0.50 threshold is illustrative. Choose a threshold using campaign capacity, expected costs, recall/precision trade-offs and calibrated probabilities.
- Assess subgroup fairness, probability calibration, data leakage, drift, privacy and regulatory obligations.
- Feature importance describes model association, not causation. SHAP and partial dependence may be added after validating the final model and data.
- Do not use churn scores as credit eligibility or other high-impact decisions without appropriate governance and legal review.

### Project structure
- `app.py`: Streamlit dashboard
- `train_model.py`: preprocessing, model training and evaluation
- `data/`: synthetic sample dataset
- `models/`: generated model artifacts after training
- `reports/`: research paper outline and executive summary
