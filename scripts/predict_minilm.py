
import os
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    DataCollatorWithPadding,
)

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)


# ============================================================
# Configuration
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

TEST_FILE = os.path.join(
    BASE_DIR,
    "test.csv"
)


# ============================================================
# MiniLM Configuration
# ============================================================

MODEL_NAME = "MiniLM-L12-H384"

MODEL_DIR = os.path.join(
    BASE_DIR,
    "minilm-l12-cybersecurity"
)


RESULTS_DIR = os.path.join(
    MODEL_DIR,
    "evaluation"
)


os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)


MAX_LENGTH = 512


# ============================================================
# Device
# ============================================================

print("=" * 70)
print("DEVICE")
print("=" * 70)

print(
    "PyTorch version:",
    torch.__version__
)

print(
    "CUDA available:",
    torch.cuda.is_available()
)


if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    print(
        "CUDA memory:",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / 1024**3,
            2
        ),
        "GB"
    )


device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


print(
    "Using:",
    device
)


# ============================================================
# Load label mapping
# ============================================================

print("\nLoading label mapping...")


label_mapping_file = os.path.join(
    MODEL_DIR,
    "label_mapping.json"
)


if not os.path.exists(label_mapping_file):

    raise FileNotFoundError(
        f"Label mapping not found:\n"
        f"{label_mapping_file}"
    )


with open(
    label_mapping_file,
    "r",
    encoding="utf-8"
) as f:

    label_mapping = json.load(f)


label2id = label_mapping["label2id"]


id2label = {
    int(k): v
    for k, v in label_mapping["id2label"].items()
}


num_labels = len(label2id)


print(
    "Number of classes:",
    num_labels
)


print("\nClasses:")


for i in range(num_labels):

    print(
        f"{i:3d} -> {id2label[i]}"
    )


# ============================================================
# Load test.csv
# ============================================================

print("\n" + "=" * 70)
print("LOADING TEST DATA")
print("=" * 70)


test_df = pd.read_csv(
    TEST_FILE
)


print(
    "Test shape:",
    test_df.shape
)


print("\nColumns:")


print(
    list(test_df.columns)
)


# ============================================================
# Validate required columns
# ============================================================

required_columns = [
    "text",
    "domain",
    "label"
]


missing = (
    set(required_columns)
    - set(test_df.columns)
)


if missing:

    raise ValueError(
        f"test.csv is missing columns: {missing}"
    )


# ============================================================
# Clean data
# ============================================================

test_df["text"] = (
    test_df["text"]
    .fillna("")
    .astype(str)
)


test_df["domain"] = (
    test_df["domain"]
    .fillna("")
    .astype(str)
    .str.strip()
)


test_df["label"] = (
    test_df["label"]
    .fillna("")
    .astype(str)
    .str.strip()
)


# ============================================================
# Convert labels to IDs
# ============================================================

test_df["labels"] = (
    test_df["label"]
    .map(label2id)
)


if test_df["labels"].isna().any():

    unknown_labels = (
        test_df.loc[
            test_df["labels"].isna(),
            "label"
        ]
        .unique()
    )


    raise ValueError(
        f"Unknown labels in test.csv: "
        f"{unknown_labels}"
    )


test_df["labels"] = (
    test_df["labels"]
    .astype(int)
)


# ============================================================
# Show class distribution
# ============================================================

print("\n" + "=" * 70)
print("TEST CLASS DISTRIBUTION")
print("=" * 70)


class_distribution = (
    test_df["label"]
    .value_counts()
    .sort_index()
)


print(
    class_distribution
)


class_distribution.to_csv(
    os.path.join(
        RESULTS_DIR,
        "test_class_distribution.csv"
    )
)


# ============================================================
# Convert to HuggingFace Dataset
# ============================================================

test_dataset = Dataset.from_pandas(
    test_df[
        [
            "text",
            "domain",
            "labels"
        ]
    ],
    preserve_index=False
)


# ============================================================
# Tokenizer
# ============================================================

print(
    "\nLoading MiniLM tokenizer..."
)


tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR
)


# ============================================================
# Tokenization
# ============================================================

def tokenize_function(examples):

    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_LENGTH
    )


print(
    "Tokenizing test data..."
)


test_dataset = test_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=[
        "text",
        "domain"
    ]
)


# ============================================================
# Data collator
# ============================================================

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)


# ============================================================
# Load trained model
# ============================================================

print("\n" + "=" * 70)
print(
    f"LOADING TRAINED {MODEL_NAME.upper()} MODEL"
)
print("=" * 70)


model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR
)


model.to(device)


model.eval()


# ============================================================
# Model information
# ============================================================

total_parameters = sum(
    p.numel()
    for p in model.parameters()
)


trainable_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)


print("\nModel information:")


print(
    "Model:",
    MODEL_NAME
)


print(
    "Total parameters:",
    f"{total_parameters:,}"
)


print(
    "Trainable parameters:",
    f"{trainable_parameters:,}"
)


# ============================================================
# Trainer
# ============================================================

trainer = Trainer(

    model=model,

    tokenizer=tokenizer,

    data_collator=data_collator
)


# ============================================================
# Run predictions
# ============================================================

print("\n" + "=" * 70)
print(
    f"RUNNING {MODEL_NAME.upper()} TEST PREDICTIONS"
)
print("=" * 70)


prediction_output = trainer.predict(
    test_dataset
)


logits = prediction_output.predictions


true_labels = prediction_output.label_ids


predicted_labels = np.argmax(
    logits,
    axis=-1
)


# ============================================================
# Probabilities / confidence
# ============================================================

probabilities = torch.softmax(
    torch.tensor(logits),
    dim=-1
).numpy()


confidence = probabilities.max(
    axis=1
)


# ============================================================
# Basic metrics
# ============================================================

accuracy = accuracy_score(
    true_labels,
    predicted_labels
)


precision_weighted, recall_weighted, f1_weighted, _ = (
    precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        average="weighted",
        zero_division=0
    )
)


precision_macro, recall_macro, f1_macro, _ = (
    precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        average="macro",
        zero_division=0
    )
)


precision_micro, recall_micro, f1_micro, _ = (
    precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        average="micro",
        zero_division=0
    )
)


# ============================================================
# Print overall metrics
# ============================================================

print("\n" + "=" * 70)
print(
    f"{MODEL_NAME.upper()} OVERALL TEST METRICS"
)
print("=" * 70)


print(
    f"Accuracy:             {accuracy:.4f}"
)


print(
    f"Precision (macro):    {precision_macro:.4f}"
)


print(
    f"Recall (macro):       {recall_macro:.4f}"
)


print(
    f"F1 (macro):           {f1_macro:.4f}"
)


print(
    f"Precision (weighted): {precision_weighted:.4f}"
)


print(
    f"Recall (weighted):    {recall_weighted:.4f}"
)


print(
    f"F1 (weighted):        {f1_weighted:.4f}"
)


print(
    f"Precision (micro):    {precision_micro:.4f}"
)


print(
    f"Recall (micro):       {recall_micro:.4f}"
)


print(
    f"F1 (micro):           {f1_micro:.4f}"
)


# ============================================================
# Save overall metrics
# ============================================================

metrics = {

    "model_name": MODEL_NAME,

    "model_directory": MODEL_DIR,

    "total_parameters": total_parameters,

    "trainable_parameters": trainable_parameters,

    "num_classes": num_labels,

    "test_samples": len(test_df),

    "max_length": MAX_LENGTH,

    "accuracy": accuracy,

    "precision_macro": precision_macro,

    "recall_macro": recall_macro,

    "f1_macro": f1_macro,

    "precision_weighted": precision_weighted,

    "recall_weighted": recall_weighted,

    "f1_weighted": f1_weighted,

    "precision_micro": precision_micro,

    "recall_micro": recall_micro,

    "f1_micro": f1_micro,
}


with open(
    os.path.join(
        RESULTS_DIR,
        "metrics.json"
    ),
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )


# ============================================================
# Classification report
# ============================================================

print("\n" + "=" * 70)
print(
    f"{MODEL_NAME.upper()} CLASSIFICATION REPORT"
)
print("=" * 70)


class_names = [
    id2label[i]
    for i in range(num_labels)
]


report = classification_report(
    true_labels,
    predicted_labels,
    labels=list(range(num_labels)),
    target_names=class_names,
    digits=4,
    zero_division=0
)


print(
    report
)


with open(
    os.path.join(
        RESULTS_DIR,
        "classification_report.txt"
    ),
    "w",
    encoding="utf-8"
) as f:

    f.write(
        report
    )


# ============================================================
# Classification report as CSV
# ============================================================

report_dict = classification_report(
    true_labels,
    predicted_labels,
    labels=list(range(num_labels)),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)


report_df = pd.DataFrame(
    report_dict
).transpose()


report_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "classification_report.csv"
    )
)


# ============================================================
# Confusion Matrix
# ============================================================

cm = confusion_matrix(
    true_labels,
    predicted_labels,
    labels=list(range(num_labels))
)


print("\n" + "=" * 70)
print(
    f"{MODEL_NAME.upper()} CONFUSION MATRIX"
)
print("=" * 70)


cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
)


print(
    cm_df
)


# ============================================================
# Save confusion matrix
# ============================================================

cm_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "confusion_matrix.csv"
    )
)


# ============================================================
# Plot confusion matrix
# ============================================================

plt.figure(
    figsize=(
        max(10, num_labels * 0.7),
        max(8, num_labels * 0.7)
    )
)


sns.heatmap(
    cm_df,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)


plt.title(
    f"{MODEL_NAME} Test Confusion Matrix"
)


plt.xlabel(
    "Predicted Label"
)


plt.ylabel(
    "True Label"
)


plt.tight_layout()


plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "confusion_matrix.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


plt.close()


# ============================================================
# Normalized Confusion Matrix
# ============================================================

cm_normalized = (
    cm.astype(float)
    / cm.sum(
        axis=1,
        keepdims=True
    )
)


# Avoid NaN if a class has zero samples

cm_normalized = np.nan_to_num(
    cm_normalized
)


cm_normalized_df = pd.DataFrame(
    cm_normalized,
    index=class_names,
    columns=class_names
)


print("\n" + "=" * 70)
print(
    f"{MODEL_NAME.upper()} NORMALIZED CONFUSION MATRIX"
)
print("=" * 70)


print(
    cm_normalized_df.round(4)
)


# ============================================================
# Save normalized matrix
# ============================================================

cm_normalized_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "confusion_matrix_normalized.csv"
    )
)


# ============================================================
# Plot normalized confusion matrix
# ============================================================

plt.figure(
    figsize=(
        max(10, num_labels * 0.7),
        max(8, num_labels * 0.7)
    )
)


sns.heatmap(
    cm_normalized_df,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    vmin=0,
    vmax=1,
    xticklabels=class_names,
    yticklabels=class_names
)


plt.title(
    f"Normalized {MODEL_NAME} Test Confusion Matrix"
)


plt.xlabel(
    "Predicted Label"
)


plt.ylabel(
    "True Label"
)


plt.tight_layout()


plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "confusion_matrix_normalized.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


plt.close()


# ============================================================
# Save predictions
# ============================================================

predicted_label_names = [
    id2label[int(i)]
    for i in predicted_labels
]


test_results_df = test_df.copy()


test_results_df["predicted_label"] = (
    predicted_label_names
)


test_results_df["confidence"] = (
    confidence
)


test_results_df["correct"] = (
    test_results_df["labels"]
    ==
    predicted_labels
)


test_results_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "test_predictions.csv"
    ),
    index=False
)


# ============================================================
# Error analysis
# ============================================================

errors_df = test_results_df[
    test_results_df["correct"] == False
].copy()


errors_df.to_csv(
    os.path.join(
        RESULTS_DIR,
        "misclassified_samples.csv"
    ),
    index=False
)


# ============================================================
# Save final summary
# ============================================================

final_summary = {

    "model_name": MODEL_NAME,

    "model_directory": MODEL_DIR,

    "total_parameters": total_parameters,

    "trainable_parameters": trainable_parameters,

    "number_of_classes": num_labels,

    "total_test_samples": len(test_results_df),

    "correct_predictions": int(
        test_results_df["correct"].sum()
    ),

    "incorrect_predictions": int(
        (~test_results_df["correct"]).sum()
    ),

    "accuracy": accuracy,

    "macro_precision": precision_macro,

    "macro_recall": recall_macro,

    "macro_f1": f1_macro,

    "weighted_precision": precision_weighted,

    "weighted_recall": recall_weighted,

    "weighted_f1": f1_weighted,

    "micro_precision": precision_micro,

    "micro_recall": recall_micro,

    "micro_f1": f1_micro,
}


with open(
    os.path.join(
        RESULTS_DIR,
        "evaluation_summary.json"
    ),
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        final_summary,
        f,
        indent=4
    )


# ============================================================
# Final summary
# ============================================================

print("\n" + "=" * 70)
print(
    f"{MODEL_NAME.upper()} EVALUATION COMPLETE"
)
print("=" * 70)


print(
    f"Total test samples: "
    f"{len(test_results_df)}"
)


print(
    f"Correct predictions: "
    f"{test_results_df['correct'].sum()}"
)


print(
    f"Incorrect predictions: "
    f"{(~test_results_df['correct']).sum()}"
)


print(
    f"Accuracy: {accuracy:.4f}"
)


print(
    f"Macro F1: {f1_macro:.4f}"
)


print(
    f"Weighted F1: {f1_weighted:.4f}"
)


print("\nModel:")
print(MODEL_NAME)


print("\nResults saved to:")
print(RESULTS_DIR)

