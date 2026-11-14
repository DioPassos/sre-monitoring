import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("mlops/data/training_data.csv")

X = df.drop(columns=["cpu_target"])
y = df["cpu_target"]

# Split data chronologically
split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# MLflow configuration
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("AI-Cloud-Monitoring")

# Model parameters
n_estimators = 100
max_depth = 5

# Train and track experiment
with mlflow.start_run():

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=2,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    # Evaluation
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    # Log parameters
    mlflow.log_param("model", "RandomForestRegressor")
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_param("min_samples_leaf", 2)
    mlflow.log_param("training_samples", len(X_train))
    mlflow.log_param("testing_samples", len(X_test))
    mlflow.log_param("prediction_horizon", "5 minutes")

    # Log metrics
    mlflow.log_metric("MAE", mae)
    mlflow.log_metric("RMSE", rmse)
    mlflow.log_metric("R2", r2)

    # Save model in MLflow
    mlflow.sklearn.log_model(
        model,
        name="cpu_prediction_model",
        skops_trusted_types=["sklearn.tree._tree.Tree"]
    )

    # Save local model
    joblib.dump(model, "mlops/models/cpu_model.pkl")

    # Display results
    print("\nModel Evaluation")
    print("----------------")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2 Score: {r2:.4f}")

    print("\nModel saved successfully!")
    print("Experiment logged successfully!")
