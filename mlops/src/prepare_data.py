import pandas as pd
from pathlib import Path

DATA_PATH = Path("mlops/data/metrics.csv")
OUTPUT_PATH = Path("mlops/data/clean_metrics.csv")

df = pd.read_csv(DATA_PATH)

print("Original dataset:")
print(df.head())
print("\nMissing values:")
print(df.isnull().sum())

# Convert timestamp
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

# Convert metrics to numeric values
df["cpu_usage_percent"] = pd.to_numeric(
    df["cpu_usage_percent"], errors="coerce"
)

df["ram_usage_percent"] = pd.to_numeric(
    df["ram_usage_percent"], errors="coerce"
)

# Sort by time
df = df.sort_values("timestamp")

# Fill missing values
df[["cpu_usage_percent", "ram_usage_percent"]] = (
    df[["cpu_usage_percent", "ram_usage_percent"]]
    .interpolate(method="linear")
)

# Remove remaining missing values
df = df.dropna()

# Save cleaned dataset
df.to_csv(OUTPUT_PATH, index=False)

print("\nCleaned dataset:")
print(df.head())
print(f"\nTotal clean measurements: {len(df)}")
print(f"Saved to: {OUTPUT_PATH}")
