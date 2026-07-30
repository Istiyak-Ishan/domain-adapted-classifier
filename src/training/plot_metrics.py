import json

from pathlib import Path

import matplotlib.pyplot as plt


# -------------------------------------
# Load log history
# -------------------------------------

with open("reports/log_history.json") as f:

    history = json.load(f)


# -------------------------------------
# Training Loss
# -------------------------------------

losses = []

loss_epochs = []

for item in history:

    if "loss" in item:

        losses.append(item["loss"])

        loss_epochs.append(item["epoch"])


# -------------------------------------
# Evaluation Accuracy
# -------------------------------------

accuracies = []

accuracy_epochs = []

for item in history:

    if "eval_accuracy" in item:

        accuracies.append(item["eval_accuracy"])

        accuracy_epochs.append(item["epoch"])


reports = Path("reports")

reports.mkdir(exist_ok=True)


# -------------------------------------
# Plot Loss
# -------------------------------------

plt.figure(figsize=(8,5))

plt.plot(

    loss_epochs,

    losses,

    marker="o"

)

plt.title("Training Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.grid(True)

plt.savefig(reports / "training_loss.png")

plt.close()


# -------------------------------------
# Plot Accuracy
# -------------------------------------

plt.figure(figsize=(8,5))

plt.plot(

    accuracy_epochs,

    accuracies,

    marker="o"

)

plt.title("Evaluation Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.grid(True)

plt.savefig(reports / "evaluation_accuracy.png")

plt.close()


print("\nPlots saved inside reports/")