import pandas as pd

df = pd.read_csv("mlops/data/training_data.csv")

print("CPU statistics:")
print(df["cpu_usage_percent"].describe())

print("\nRAM statistics:")
print(df["ram_usage_percent"].describe())

print("\nTarget CPU statistics:")
print(df["cpu_target"].describe())

print("\nFirst 10 target values:")
print(df["cpu_target"].head(10).to_list())

print("\nLast 10 target values:")
print(df["cpu_target"].tail(10).to_list())
