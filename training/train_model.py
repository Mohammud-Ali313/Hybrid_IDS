
import pandas as pd
import numpy as np
import joblib
import os
import json

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# --------------------------------
# Step 1: File locations
# --------------------------------

dataset_file = "dataset/processed/cicids2017_clean.csv"

os.makedirs("models", exist_ok=True)

# --------------------------------
# Step 2: Set sample sizes
# --------------------------------

TRAIN_SIZE = 100000
BENIGN_TEST_SIZE = 20000
ATTACK_TEST_SIZE = 2000

train_data = []
test_data = []

feature_columns = None
train_count = 0
benign_test_count = 0

attack_counts = {}

print("Reading dataset...")

# --------------------------------
# Step 3: Read dataset in chunks
# --------------------------------

for chunk in pd.read_csv(dataset_file, chunksize=50000):

    # Clean label text
    chunk["Label"] = (
        chunk["Label"].astype(str).str.strip()
    )

    # Select numeric features only
    if feature_columns is None:

        feature_columns = [
            col for col in chunk.columns
            if col != "Label"
            and pd.api.types.is_numeric_dtype(chunk[col])
        ]

        print("Total features:", len(feature_columns))

    # Separate normal and attack traffic
    benign = chunk[
        chunk["Label"].str.upper() == "BENIGN"
    ]

    attacks = chunk[
        chunk["Label"].str.upper() != "BENIGN"
    ]

    # --------------------------------
    # Step 4: Select normal training data
    # --------------------------------

    if train_count < TRAIN_SIZE:

        remaining = TRAIN_SIZE - train_count

        selected = benign.head(remaining)

        if len(selected) > 0:

            train_data.append(
                selected[feature_columns]
            )

            train_count += len(selected)

    else:

        # Select normal testing data
        if benign_test_count < BENIGN_TEST_SIZE:

            remaining = (
                BENIGN_TEST_SIZE - benign_test_count
            )

            selected = benign.head(remaining)

            if len(selected) > 0:

                test_data.append(selected)

                benign_test_count += len(selected)

    # --------------------------------
    # Step 5: Select attack testing data
    # --------------------------------

    for label in attacks["Label"].unique():

        current_count = attack_counts.get(label, 0)

        if current_count < ATTACK_TEST_SIZE:

            remaining = ATTACK_TEST_SIZE - current_count

            selected = attacks[
                attacks["Label"] == label
            ].head(remaining)

            if len(selected) > 0:

                test_data.append(selected)

                attack_counts[label] = (
                    current_count + len(selected)
                )

    print("Training normal rows:", train_count)

    if (
        train_count >= TRAIN_SIZE
        and benign_test_count >= BENIGN_TEST_SIZE
        and all(
            count >= ATTACK_TEST_SIZE
            for count in attack_counts.values()
        )
    ):
        # Continue reading to collect remaining attack samples
        pass

# --------------------------------
# Step 6: Combine training data
# --------------------------------

X_train = pd.concat(
    train_data,
    ignore_index=True
)

test_df = pd.concat(
    test_data,
    ignore_index=True
)

X_test = test_df[feature_columns]

# Actual labels:
# 0 = Normal
# 1 = Attack

y_test = (
    test_df["Label"].str.upper() != "BENIGN"
).astype(int)

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))

print("\nTest label distribution:")
print(y_test.value_counts())

# --------------------------------
# Step 7: Replace invalid values
# --------------------------------

X_train = X_train.replace(
    [np.inf, -np.inf], np.nan
)

X_test = X_test.replace(
    [np.inf, -np.inf], np.nan
)

# Use training column averages for missing values
means = X_train.mean()

X_train = X_train.fillna(means)
X_test = X_test.fillna(means)

# --------------------------------
# Step 8: Train Isolation Forest
# --------------------------------

print("\nTraining Isolation Forest...")

model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train)

print("Model training completed!")

# --------------------------------
# Step 9: Test the model
# --------------------------------

print("\nTesting model...")

predictions = model.predict(X_test)

# Isolation Forest:
# 1  = Normal
# -1 = Anomaly

# Convert predictions:
# 0 = Normal
# 1 = Attack

y_pred = np.where(predictions == -1, 1, 0)


# Save actual and predicted results

os.makedirs("results", exist_ok=True)

# Calculate anomaly scores
anomaly_scores = -model.decision_function(X_test)

# Save predictions
result_data = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred,
    "Anomaly_Score": anomaly_scores
})

result_data.to_csv(
    "results/predictions.csv",
    index=False
)

# Calculate evaluation metrics
metrics = {
    "Accuracy": float(accuracy_score(y_test, y_pred)),
    "Precision": float(precision_score(
        y_test, y_pred, zero_division=0
    )),
    "Recall": float(recall_score(
        y_test, y_pred, zero_division=0
    )),
    "F1 Score": float(f1_score(
        y_test, y_pred, zero_division=0
    ))
}

# Save metrics
with open("results/metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("Results saved successfully!")


# --------------------------------
# Step 10: Evaluation
# --------------------------------

print("\n========== MODEL RESULTS ==========")

print(
    "Accuracy:",
    accuracy_score(y_test, y_pred)
)

print(
    "Precision:",
    precision_score(y_test, y_pred, zero_division=0)
)

print(
    "Recall:",
    recall_score(y_test, y_pred, zero_division=0)
)

print(
    "F1 Score:",
    f1_score(y_test, y_pred, zero_division=0)
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Attack"],
        zero_division=0
    )
)

# --------------------------------
# Step 11: Save model
# --------------------------------

model_information = {
    "model": model,
    "features": feature_columns,
    "fill_values": means
}

joblib.dump(
    model_information,
    "models/ids_model.pkl"
)

print("\nModel saved successfully!")
print("Location: models/ids_model.pkl")
