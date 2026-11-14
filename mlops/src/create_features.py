import pandas as pd

INPUT = "mlops/data/clean_metrics.csv"
OUTPUT = "mlops/data/training_data.csv"

df = pd.read_csv(INPUT)

df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

# Sort measurements chronologically
df = df.sort_values("timestamp").reset_index(drop=True)

# Previous CPU and RAM measurements
df["cpu_previous"] = df["cpu_usage_percent"].shift(1)
df["ram_previous"] = df["ram_usage_percent"].shift(1)

# CPU usage 5 minutes later (20 measurements x 15 seconds)
df["cpu_target"] = df["cpu_usage_percent"].shift(-20)

# Remove incomplete rows
df = df.dropna()

# Select ML features and target
df = df[
    [
        "cpu_usage_percent",
        "ram_usage_percent",
        "cpu_previous",
        "ram_previous",
        "cpu_target"
    ]
]

df.to_csv(OUTPUT, index=False)

print("Training dataset created!")
print(df.head())
print("\nDataset shape:", df.shape)
print("Saved to:", OUTPUT)
