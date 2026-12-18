
import pandas as pd
import matplotlib.pyplot as plt
import json
import os

from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    average_precision_score
)

# --------------------------------
# Step 1: Read saved results
# --------------------------------

results_folder = "results"

predictions = pd.read_csv(
    results_folder + "/predictions.csv"
)

with open(results_folder + "/metrics.json", "r") as file:
    metrics = json.load(file)

os.makedirs("results/graphs", exist_ok=True)

# --------------------------------
# Graph 1: Performance Metrics
# --------------------------------

names = list(metrics.keys())
values = list(metrics.values())

plt.figure(figsize=(8, 5))

bars = plt.bar(names, values)

plt.title("Isolation Forest Performance Metrics")
plt.ylabel("Score")
plt.ylim(0, 1)

for bar, value in zip(bars, values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.3f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig("results/graphs/performance_metrics.png")
plt.show()

# --------------------------------
# Graph 2: Confusion Matrix
# --------------------------------

cm = confusion_matrix(
    predictions["Actual"],
    predictions["Predicted"]
)

plt.figure(figsize=(6, 5))

plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix")
plt.colorbar()

plt.xticks([0, 1], ["Normal", "Attack"])
plt.yticks([0, 1], ["Normal", "Attack"])

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

for i in range(2):
    for j in range(2):
        plt.text(
            j, i, str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()
plt.savefig("results/graphs/confusion_matrix.png")
plt.show()

# --------------------------------
# Graph 3: Actual Class Distribution
# --------------------------------

normal_count = (predictions["Actual"] == 0).sum()
attack_count = (predictions["Actual"] == 1).sum()

plt.figure(figsize=(7, 5))

plt.bar(
    ["Normal", "Attack"],
    [normal_count, attack_count]
)

plt.title("Test Dataset Class Distribution")
plt.ylabel("Number of Flows")

plt.tight_layout()
plt.savefig("results/graphs/class_distribution.png")
plt.show()

# --------------------------------
# Graph 4: Normal vs Attack Detection
# --------------------------------

normal_detected = (
    (predictions["Actual"] == 0) &
    (predictions["Predicted"] == 0)
).sum()

normal_misclassified = (
    (predictions["Actual"] == 0) &
    (predictions["Predicted"] == 1)
).sum()

attack_detected = (
    (predictions["Actual"] == 1) &
    (predictions["Predicted"] == 1)
).sum()

attack_missed = (
    (predictions["Actual"] == 1) &
    (predictions["Predicted"] == 0)
).sum()

labels = [
    "Normal Correct",
    "Normal Wrong",
    "Attack Detected",
    "Attack Missed"
]

counts = [
    normal_detected,
    normal_misclassified,
    attack_detected,
    attack_missed
]

plt.figure(figsize=(9, 5))

plt.bar(labels, counts)

plt.title("Normal and Attack Detection Results")
plt.ylabel("Number of Flows")
plt.xticks(rotation=15)

plt.tight_layout()
plt.savefig("results/graphs/detection_results.png")
plt.show()

# --------------------------------
# Graph 5: Precision-Recall Curve
# --------------------------------

precision, recall, thresholds = precision_recall_curve(
    predictions["Actual"],
    predictions["Anomaly_Score"]
)

ap_score = average_precision_score(
    predictions["Actual"],
    predictions["Anomaly_Score"]
)

plt.figure(figsize=(7, 5))

plt.plot(recall, precision)

plt.title("Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")

plt.xlim(0, 1)
plt.ylim(0, 1.05)

plt.text(
    0.05, 0.05,
    f"Average Precision: {ap_score:.3f}"
)

plt.tight_layout()
plt.savefig("results/graphs/precision_recall_curve.png")
plt.show()

print("\nAll graphs created successfully!")
print("Check the results/graphs folder.")
