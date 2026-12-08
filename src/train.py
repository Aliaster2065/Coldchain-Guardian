
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# 1. Load dataset
data = pd.read_csv("data/refrigerator_readings.csv")

# 2. Select input features and target
features = [
    "inside_temp",
    "humidity",
    "outside_temp",
    "temp_change",
    "temp_change_3"
]

X = data[features]
y = data["fault_label"]

# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Set up MLflow experiment
mlflow.set_experiment("ColdChain Fault Detection")

# 5. Start an MLflow run
with mlflow.start_run():

    # Model settings
    n_trees = 200

    model = RandomForestClassifier(
        n_estimators=n_trees,
        random_state=42
    )

    # 6. Train model
    model.fit(X_train, y_train)

    # 7. Make predictions
    predictions = model.predict(X_test)

    # 8. Calculate metrics
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    # 9. Print results
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # 10. Record parameters in MLflow
    mlflow.log_param("algorithm", "Random Forest")
    mlflow.log_param("n_estimators", n_trees)
    mlflow.log_param("test_size", 0.2)
    mlflow.log_param("random_state", 42)

    # 11. Record metrics in MLflow
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)

    # 12. Save model locally
    Path("models").mkdir(exist_ok=True)

    joblib.dump(model, "models/fault_detector.joblib")

    # 13. Save model as an MLflow artifact
    mlflow.sklearn.log_model(
    model,
    name="random_forest_model",
    skops_trusted_types=["sklearn.tree._tree.Tree"]
)

    print("\nExperiment recorded in MLflow!")
