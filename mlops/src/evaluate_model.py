import pandas as pd
import joblib

from sklearn.metrics import mean_absolute_error

df = pd.read_csv("mlops/data/training_data.csv")

X = df.drop(columns=["cpu_target"])
y = df["cpu_target"]

split_index = int(len(df) * 0.8)

X_test = X.iloc[split_index:]
y_test = y.iloc[split_index:]

model = joblib.load("mlops/models/cpu_model.pkl")

predictions = model.predict(X_test)

# Simple baseline: always predict the training average
training_average = y.iloc[:split_index].mean()
baseline_predictions = [training_average] * len(y_test)

print("Actual CPU statistics:")
print(y_test.describe())

print("\nModel MAE:")
print(mean_absolute_error(y_test, predictions))

print("\nBaseline MAE:")
print(mean_absolute_error(y_test, baseline_predictions))

print("\nActual vs Predicted:")
for actual, predicted in zip(y_test.head(10), predictions[:10]):
    print(f"Actual: {actual:.3f}% | Predicted: {predicted:.3f}%")
