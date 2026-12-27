import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X, y = load_iris(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

with mlflow.start_run():
    n = 50
    model = RandomForestClassifier(n_estimators=n).fit(Xtr, ytr)
    acc = accuracy_score(yte, model.predict(Xte))
    mlflow.log_param("n_estimators", n)
    mlflow.log_metric("accuracy", acc)
    mlflow.sklearn.log_model(
        model, name="model", skops_trusted_types=["sklearn.tree._tree.Tree"]
    )
    print("Accuracy:", acc)
