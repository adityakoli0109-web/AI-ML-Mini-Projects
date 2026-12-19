import pandas as pd
from sklearn.datasets import fetch_california_housing
from pathlib import Path

# Download California Housing Dataset
print("Downloading California Housing Dataset...")

housing = fetch_california_housing(as_frame=True)

# Convert dataset into DataFrame
df = housing.frame

# Get project root directory
project_root = Path(__file__).resolve().parent.parent

# Define dataset folder
dataset_folder = project_root / "dataset"

# Create dataset folder if it doesn't exist
dataset_folder.mkdir(exist_ok=True)

# Save CSV file
csv_path = dataset_folder / "housing.csv"
df.to_csv(csv_path, index=False)

print("\nDataset downloaded successfully!")
print("Dataset saved at:", csv_path)

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())