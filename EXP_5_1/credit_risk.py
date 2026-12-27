import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

# 1. Load the local teaching dataset
data = pd.read_csv("credit_risk_dataset.csv")

# 2. Separate input features and target
X = data.drop("default", axis=1)
y = data["default"]  # 0 = no default, 1 = default

# 3. Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 5. Predict classes and default probabilities
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

# 6. Evaluate
accuracy = accuracy_score(y_test, predictions)
roc_auc = roc_auc_score(y_test, probabilities)
cm = confusion_matrix(y_test, predictions)

# 7. Track the experiment using MLflow
mlflow.set_experiment("Credit_Risk_Experiment")
with mlflow.start_run() as run:
    mlflow.log_param("model", "Logistic Regression")
    mlflow.log_param("test_size", 0.2)
    mlflow.log_param("random_state", 42)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("roc_auc", roc_auc)
    mlflow.sklearn.log_model(model, artifact_path="credit_risk_model")

print("Model training completed")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Accuracy:", round(accuracy, 3))
print("ROC-AUC:", round(roc_auc, 3))
print("Confusion matrix:")
print(cm)
print("MLflow tracking completed")
print("Run ID:", run.info.run_id)
