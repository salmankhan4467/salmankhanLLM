import os
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from torch.utils.data import DataLoader

from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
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

# IMPORTANT:
# Must match the OUTPUT_DIR used in train.py
MODEL_DIR = os.path.join(
    BASE_DIR,
    "albert-base-cybersecurity"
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

# Batch size used during prediction
PREDICT_BATCH_SIZE = 8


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
# Check model directory
# ============================================================

print("\n" + "=" * 70)
print("CHECKING TRAINED ALBERT MODEL")
print("=" * 70)

if not os.path.exists(MODEL_DIR):

    raise FileNotFoundError(
        f"Model directory not found:\n{MODEL_DIR}"
    )

print(
    "Model directory:",
    MODEL_DIR
)


# ============================================================
# Check required model files
# ============================================================

config_file = os.path.join(
    MODEL_DIR,
    "config.json"
)

if not os.path.exists(config_file):

    raise FileNotFoundError(
        "config.json not found in model directory:\n"
        f"{MODEL_DIR}"
    )

label_mapping_file = os.path.join(
    MODEL_DIR,
    "label_mapping.json"
)

if not os.path.exists(label_mapping_file):

    raise FileNotFoundError(
        "label_mapping.json not found:\n"
        f"{label_mapping_file}"
    )


# ============================================================
# Load label mapping
# ============================================================

print("\n" + "=" * 70)
print("LOADING LABEL MAPPING")
print("=" * 70)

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

if not os.path.exists(TEST_FILE):

    raise FileNotFoundError(
        f"test.csv not found:\n{TEST_FILE}"
    )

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
# Check empty text
# ============================================================

empty_text_count = (
    test_df["text"]
    .str.strip()
    .eq("")
    .sum()
)

if empty_text_count > 0:

    print(
        f"\nWARNING: "
        f"{empty_text_count} test samples have empty text."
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
        "Unknown labels found in test.csv:\n"
        f"{unknown_labels}"
    )

test_df["labels"] = (
    test_df["labels"]
    .astype(int)
)


# ============================================================
# Show test class distribution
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
# Create HuggingFace Dataset
# ============================================================

print("\nCreating HuggingFace test dataset...")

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
# Load tokenizer
# ============================================================

print("\n" + "=" * 70)
print("LOADING ALBERT TOKENIZER")
print("=" * 70)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR
)

print(
    "Tokenizer loaded."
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


print("\nTokenizing test data...")

test_dataset = test_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=[
        "text",
        "domain"
    ]
)

print(
    "Tokenization complete."
)


# ============================================================
# Load trained ALBERT model
# ============================================================

print("\n" + "=" * 70)
print("LOADING TRAINED ALBERT MODEL")
print("=" * 70)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR
)

model.to(device)

model.eval()

print(
    "Trained ALBERT model loaded."
)


# ============================================================
# Data collator
# ============================================================

# IMPORTANT:
#
# ALBERT tokenized sequences have different lengths.
#
# DataCollatorWithPadding dynamically pads each batch
# to the longest sequence in that batch.
#
# return_tensors="pt" makes the collator return PyTorch tensors.

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer,
    return_tensors="pt"
)


# ============================================================
# Prepare prediction dataset
# ============================================================

print("\nPreparing prediction DataLoader...")

# Remove labels from the model input.
#
# The true labels are kept separately in test_df.
prediction_dataset = test_dataset.remove_columns(
    ["labels"]
)


# ============================================================
# DataLoader
# ============================================================

data_loader = DataLoader(
    prediction_dataset,
    batch_size=PREDICT_BATCH_SIZE,
    shuffle=False,
    collate_fn=data_collator
)

print(
    "Prediction batches:",
    len(data_loader)
)

print(
    "Prediction batch size:",
    PREDICT_BATCH_SIZE
)


# ============================================================
# Run predictions
# ============================================================

print("\n" + "=" * 70)
print("RUNNING ALBERT TEST PREDICTIONS")
print("=" * 70)

all_logits = []

model.eval()

with torch.no_grad():

    for batch_index, batch in enumerate(
        data_loader,
        start=1
    ):

        # ----------------------------------------------------
        # Move tensors to GPU / CPU
        # ----------------------------------------------------

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        # ----------------------------------------------------
        # Forward pass
        # ----------------------------------------------------

        outputs = model(
            **batch
        )

        # ----------------------------------------------------
        # Store logits on CPU
        # ----------------------------------------------------

        batch_logits = (
            outputs.logits
            .detach()
            .cpu()
            .numpy()
        )

        all_logits.append(
            batch_logits
        )

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if (
            batch_index == 1
            or batch_index % 100 == 0
            or batch_index == len(data_loader)
        ):

            processed = min(
                batch_index * PREDICT_BATCH_SIZE,
                len(test_df)
            )

            print(
                f"Processed "
                f"{processed:,}/"
                f"{len(test_df):,} samples "
                f"({batch_index:,}/"
                f"{len(data_loader):,} batches)"
            )


# ============================================================
# Combine logits
# ============================================================

print("\nCombining prediction results...")

logits = np.concatenate(
    all_logits,
    axis=0
)


# ============================================================
# True labels
# ============================================================

true_labels = (
    test_df["labels"]
    .to_numpy()
)


# ============================================================
# Predicted labels
# ============================================================

predicted_labels = np.argmax(
    logits,
    axis=-1
)


# ============================================================
# Sanity checks
# ============================================================

print(
    "\nLogits shape:",
    logits.shape
)

print(
    "True labels:",
    len(true_labels)
)

print(
    "Predicted labels:",
    len(predicted_labels)
)

if len(predicted_labels) != len(test_df):

    raise RuntimeError(
        "Number of predictions does not match "
        "number of test samples."
    )

if logits.shape[1] != num_labels:

    raise RuntimeError(
        f"Model returned {logits.shape[1]} classes, "
        f"but label_mapping.json contains "
        f"{num_labels} classes."
    )

print(
    "Predictions complete."
)


# ============================================================
# Probabilities / confidence
# ============================================================

probabilities = torch.softmax(
    torch.tensor(logits),
    dim=-1
).numpy()

confidence = (
    probabilities.max(
        axis=1
    )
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
print("OVERALL ALBERT TEST METRICS")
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

    "model": "albert-base-v2",

    "accuracy": float(accuracy),

    "precision_macro": float(precision_macro),
    "recall_macro": float(recall_macro),
    "f1_macro": float(f1_macro),

    "precision_weighted": float(precision_weighted),
    "recall_weighted": float(recall_weighted),
    "f1_weighted": float(f1_weighted),

    "precision_micro": float(precision_micro),
    "recall_micro": float(recall_micro),
    "f1_micro": float(f1_micro),

    "test_samples": int(len(test_df))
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
print("ALBERT CLASSIFICATION REPORT")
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
print("ALBERT CONFUSION MATRIX")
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
    "ALBERT-base-v2 Test Confusion Matrix"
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

row_sums = cm.sum(
    axis=1,
    keepdims=True
)


cm_normalized = np.divide(
    cm.astype(float),
    row_sums,
    out=np.zeros_like(
        cm,
        dtype=float
    ),
    where=row_sums != 0
)


cm_normalized_df = pd.DataFrame(
    cm_normalized,
    index=class_names,
    columns=class_names
)


print("\n" + "=" * 70)
print("NORMALIZED ALBERT CONFUSION MATRIX")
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
    "Normalized ALBERT-base-v2 Test Confusion Matrix"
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


# ============================================================
# Add predicted class ID
# ============================================================

test_results_df["predicted_label_id"] = (
    predicted_labels
)


# ============================================================
# Save all test predictions
# ============================================================

test_predictions_file = os.path.join(
    RESULTS_DIR,
    "test_predictions.csv"
)


test_results_df.to_csv(
    test_predictions_file,
    index=False
)


# ============================================================
# Error analysis
# ============================================================

errors_df = test_results_df[
    test_results_df["correct"] == False
].copy()


errors_file = os.path.join(
    RESULTS_DIR,
    "misclassified_samples.csv"
)


errors_df.to_csv(
    errors_file,
    index=False
)


# ============================================================
# Confidence statistics
# ============================================================

confidence_stats = {

    "mean_confidence": float(
        confidence.mean()
    ),

    "median_confidence": float(
        np.median(confidence)
    ),

    "minimum_confidence": float(
        confidence.min()
    ),

    "maximum_confidence": float(
        confidence.max()
    )
}


with open(
    os.path.join(
        RESULTS_DIR,
        "confidence_statistics.json"
    ),
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        confidence_stats,
        f,
        indent=4
    )


# ============================================================
# Final summary
# ============================================================

correct_count = int(
    test_results_df["correct"].sum()
)

incorrect_count = int(
    (~test_results_df["correct"]).sum()
)


print("\n" + "=" * 70)
print("ALBERT EVALUATION COMPLETE")
print("=" * 70)


print(
    f"Total test samples: "
    f"{len(test_results_df):,}"
)


print(
    f"Correct predictions: "
    f"{correct_count:,}"
)


print(
    f"Incorrect predictions: "
    f"{incorrect_count:,}"
)


print(
    f"Accuracy: "
    f"{accuracy:.4f}"
)


print(
    f"Macro F1: "
    f"{f1_macro:.4f}"
)


print(
    f"Weighted F1: "
    f"{f1_weighted:.4f}"
)


print(
    f"Mean confidence: "
    f"{confidence.mean():.4f}"
)


print("\nFiles saved to:")

print(
    RESULTS_DIR
)

print("\nMain output files:")

print(
    "- metrics.json"
)

print(
    "- classification_report.txt"
)

print(
    "- classification_report.csv"
)

print(
    "- confusion_matrix.csv"
)

print(
    "- confusion_matrix.png"
)

print(
    "- confusion_matrix_normalized.csv"
)

print(
    "- confusion_matrix_normalized.png"
)

print(
    "- test_predictions.csv"
)

print(
    "- misclassified_samples.csv"
)

print(
    "- confidence_statistics.json"
)

print("\nEvaluation finished successfully.")
