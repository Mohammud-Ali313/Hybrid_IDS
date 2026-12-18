
import pandas as pd
import numpy as np
import os
import glob

# Step 1: Set dataset folder path

input_folder = "dataset/CIC-IDS2017/"
output_folder = "dataset/processed/"

# Create processed folder if it does not exist
os.makedirs(output_folder, exist_ok=True)

# Step 2: Find all CSV files

csv_files = glob.glob(input_folder + "**/*.csv", recursive=True)

print("Total CSV files found:", len(csv_files))

# Step 3: Read and combine all CSV files

data_list = []

for file in csv_files:

    print("Reading:", file)

    df = pd.read_csv(file, low_memory=False)

    data_list.append(df)

# Combine all data into one DataFrame
data = pd.concat(data_list, ignore_index=True)

print("\nDataset loaded successfully!")

# Step 4: Clean column names

data.columns = data.columns.str.strip()

# Step 5: Remove duplicate columns
data = data.loc[:, ~data.columns.duplicated()]

# Step 6: Check Label column

if "Label" not in data.columns:
    raise ValueError("Label column not found!")

# Step 7: Remove rows without labels

data = data.dropna(subset=["Label"])

data["Label"] = data["Label"].astype(str).str.strip()

# Step 8: Convert feature columns to numeric

feature_columns = data.columns.drop("Label")

for col in feature_columns:
    data[col] = pd.to_numeric(data[col], errors="coerce")

# Step 9: Replace infinite values

data.replace([np.inf, -np.inf], np.nan, inplace=True)

# Step 10: Remove missing values

data.dropna(inplace=True)

# Step 11: Remove duplicate rows

data.drop_duplicates(inplace=True)

# Step 12: Save cleaned dataset

output_file = output_folder + "cicids2017_clean.csv"

data.to_csv(output_file, index=False)

# Step 13: Show final information

print("\n========== DATASET SUMMARY ==========")

print("Total rows:", len(data))

print("Total columns:", len(data.columns))

print("Number of features:", len(data.columns) - 1)

print("\nLabel distribution:")

print(data["Label"].value_counts())

print("\nClean dataset saved successfully!")
print("Location:", output_file)
