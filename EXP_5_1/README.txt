MODULE 5 – EXPERIMENT 5(a): DEVELOPING A CREDIT RISK MODEL

Files
- credit_risk_dataset.csv : 1,000-row synthetic teaching dataset
- credit_risk.py          : Logistic Regression, evaluation and MLflow tracking
- requirements.txt        : required Python packages

Dataset columns
- age
- annual_income
- loan_amount
- loan_duration_months
- credit_history_score
- default (target: 0 = no default, 1 = default)

IMPORTANT
This is a synthetic teaching dataset generated for this practical. It is not the UCI German Credit
dataset and must not be used to make real lending decisions.

Windows PowerShell (Python 3.12 recommended)
1. py -3.12 -m venv mlops_env
2. .\mlops_env\Scripts\Activate.ps1
   If PowerShell blocks activation:
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\mlops_env\Scripts\Activate.ps1
3. python -m pip install --upgrade pip
4. pip install -r requirements.txt
5. python credit_risk.py
6. In a second terminal, activate the same environment and run:
   python -m mlflow ui
7. Open http://127.0.0.1:5000 and select Credit_Risk_Experiment.

The printed Accuracy and ROC-AUC are calculated at runtime. MLflow logs the algorithm and split
parameters, metrics, and the trained model artifact. This simple practical demonstrates MLflow
experiment/run tracking; it does not implement model registry promotion or production lending.
