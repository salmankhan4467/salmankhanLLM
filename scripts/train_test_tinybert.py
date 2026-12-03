
import os
import json
import time

import numpy as np
import pandas as pd
import torch

from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)


# ============================================================
# Configuration
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


# ------------------------------------------------------------
# Dataset files
# ------------------------------------------------------------

TRAIN_FILE = os.path.join(
    BASE_DIR,
    "train.csv"
)

VAL_FILE = os.path.join(
    BASE_DIR,
    "validation.csv"
)

TEST_FILE = os.path.join(
    BASE_DIR,
    "test.csv"
)


# ------------------------------------------------------------
# TinyBERT model
# ------------------------------------------------------------

MODEL_NAME = "huawei-noah/TinyBERT_General_4L_312D"


# ------------------------------------------------------------
# Output directory
# ------------------------------------------------------------

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "tinybert-cybersecurity"
)


# ------------------------------------------------------------
# Training configuration
# ------------------------------------------------------------

MAX_LENGTH = 512

BATCH_SIZE = int(os.environ.get("ETHAD_BATCH", 8))

EVAL_BATCH_SIZE = 8

EPOCHS = int(os.environ.get("ETHAD_EPOCHS", 50))
LEARNING_RATE = float(os.environ.get("ETHAD_LR", 2e-5))
GRAD_ACCUM = int(os.environ.get("ETHAD_ACCUM", 16))
EARLY_STOP_PATIENCE = int(os.environ.get("ETHAD_PATIENCE", 3))

SEED = 42


# ============================================================
# Create output directory
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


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
# Load CSV files
# ============================================================

print("\n" + "=" * 70)
print("LOADING DATASETS")
print("=" * 70)

print(
    "Train file:",
    TRAIN_FILE
)

print(
    "Validation file:",
    VAL_FILE
)

print(
    "Test file:",
    TEST_FILE
)


train_df = pd.read_csv(
    TRAIN_FILE
)

val_df = pd.read_csv(
    VAL_FILE
)

test_df = pd.read_csv(
    TEST_FILE
)


print(
    "\nTrain:",
    train_df.shape
)

print(
    "Validation:",
    val_df.shape
)

print(
    "Test:",
    test_df.shape
)


# ============================================================
# Validate columns
# ============================================================

REQUIRED_COLUMNS = [
    "text",
    "domain",
    "label"
]


for name, df in [
    ("train", train_df),
    ("validation", val_df),
    ("test", test_df)
]:

    missing = (
        set(REQUIRED_COLUMNS)
        - set(df.columns)
    )

    if missing:

        raise ValueError(
            f"{name}.csv missing columns: {missing}"
        )


# ============================================================
# Clean data
# ============================================================

print("\n" + "=" * 70)
print("CLEANING DATA")
print("=" * 70)


for df in [
    train_df,
    val_df,
    test_df
]:

    # Text
    df["text"] = (
        df["text"]
        .fillna("")
        .astype(str)
        .str.strip()
    )


    # Domain
    df["domain"] = (
        df["domain"]
        .fillna("")
        .astype(str)
        .str.strip()
    )


    # Label
    df["label"] = (
        df["label"]
        .fillna("")
        .astype(str)
        .str.strip()
    )


# ============================================================
# Create global label mapping
# ============================================================

print("\n" + "=" * 70)
print("CREATING LABEL MAPPING")
print("=" * 70)


# Build mapping from all datasets so that
# every label receives the same ID.

all_labels = sorted(
    set(train_df["label"])
    |
    set(val_df["label"])
    |
    set(test_df["label"])
)


label2id = {
    label: i
    for i, label in enumerate(all_labels)
}


id2label = {
    i: label
    for label, i in label2id.items()
}


print(
    "Number of classes:",
    len(label2id)
)


print("\nLabels:")


for i, label in id2label.items():

    print(
        f"{i:3d} -> {label}"
    )


# ============================================================
# Convert labels to IDs
# ============================================================

for df in [
    train_df,
    val_df,
    test_df
]:

    df["labels"] = (
        df["label"]
        .map(label2id)
    )


    if df["labels"].isna().any():

        raise ValueError(
            "Found label without numeric mapping."
        )


    df["labels"] = (
        df["labels"]
        .astype(int)
    )


# ============================================================
# Dataset statistics
# ============================================================

print("\n" + "=" * 70)
print("DATASET STATISTICS")
print("=" * 70)


print(
    "Training samples:",
    len(train_df)
)

print(
    "Validation samples:",
    len(val_df)
)

print(
    "Test samples:",
    len(test_df)
)


print("\nTraining label distribution:")

print(
    train_df["label"]
    .value_counts()
)


# ============================================================
# Convert pandas → HuggingFace Dataset
# ============================================================

train_dataset = Dataset.from_pandas(
    train_df[
        [
            "text",
            "domain",
            "labels"
        ]
    ],
    preserve_index=False
)


val_dataset = Dataset.from_pandas(
    val_df[
        [
            "text",
            "domain",
            "labels"
        ]
    ],
    preserve_index=False
)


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

print("\n" + "=" * 70)
print("LOADING TINYBERT TOKENIZER")
print("=" * 70)


print(
    "Model:",
    MODEL_NAME
)


tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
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
    "\nTokenizing training dataset..."
)


train_dataset = train_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=[
        "text",
        "domain"
    ]
)


print(
    "Tokenizing validation dataset..."
)


val_dataset = val_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=[
        "text",
        "domain"
    ]
)


print(
    "Tokenizing test dataset..."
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
# Dynamic padding
# ============================================================

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)


# ============================================================
# Load TinyBERT
# ============================================================

print("\n" + "=" * 70)
print("LOADING TINYBERT")
print("=" * 70)


model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(label2id),
    id2label=id2label,
    label2id=label2id
)


print(
    "TinyBERT loaded successfully."
)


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


print("\n" + "=" * 70)
print("MODEL INFORMATION")
print("=" * 70)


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


print(
    "Number of classes:",
    len(label2id)
)


# ============================================================
# Metrics
# ============================================================

def compute_metrics(eval_pred):

    logits, labels = eval_pred


    predictions = np.argmax(
        logits,
        axis=-1
    )


    # Accuracy
    accuracy = accuracy_score(
        labels,
        predictions
    )


    # Weighted metrics
    precision_weighted, recall_weighted, f1_weighted, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="weighted",
            zero_division=0
        )
    )


    # Macro metrics
    precision_macro, recall_macro, f1_macro, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="macro",
            zero_division=0
        )
    )


    return {

        "accuracy": accuracy,

        "precision_weighted":
            precision_weighted,

        "recall_weighted":
            recall_weighted,

        "f1_weighted":
            f1_weighted,

        "precision_macro":
            precision_macro,

        "recall_macro":
            recall_macro,

        "f1_macro":
            f1_macro,
    }


# ============================================================
# Training arguments
# ============================================================

training_args = TrainingArguments(

    output_dir=OUTPUT_DIR,


    num_train_epochs=EPOCHS,


    learning_rate=LEARNING_RATE,


    per_device_train_batch_size=BATCH_SIZE,


    per_device_eval_batch_size=EVAL_BATCH_SIZE,


    gradient_accumulation_steps=GRAD_ACCUM,


    warmup_ratio=0.1,


    weight_decay=0.01,


    logging_dir=os.path.join(
        OUTPUT_DIR,
        "logs"
    ),


    logging_steps=100,


    eval_strategy="epoch",


    save_strategy="epoch",


    load_best_model_at_end=True,


    metric_for_best_model="f1_macro",


    greater_is_better=True,


    fp16=torch.cuda.is_available(),


    report_to="none",


    seed=SEED,


    save_total_limit=3,
)


# ============================================================
# Trainer
# ============================================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=val_dataset,

    tokenizer=tokenizer,

    data_collator=data_collator,

    compute_metrics=compute_metrics,

    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=EARLY_STOP_PATIENCE
        )
    ],
)


# ============================================================
# Training
# ============================================================

print("\n")
print("=" * 70)
print("STARTING TINYBERT TRAINING")
print("=" * 70)


print(
    "Epochs:",
    EPOCHS
)

print(
    "Batch size:",
    BATCH_SIZE
)

print(
    "Learning rate:",
    LEARNING_RATE
)

print(
    "Maximum sequence length:",
    MAX_LENGTH
)


training_start_time = time.time()


trainer.train()


training_end_time = time.time()


training_time = (
    training_end_time
    -
    training_start_time
)


print("\n" + "=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)


print(
    f"Training time: "
    f"{training_time:.2f} seconds"
)


print(
    f"Training time: "
    f"{training_time / 60:.2f} minutes"
)


# ============================================================
# Validation
# ============================================================

print("\n")
print("=" * 70)
print("VALIDATION RESULTS")
print("=" * 70)


val_results = trainer.evaluate(
    eval_dataset=val_dataset
)


for key, value in val_results.items():

    if isinstance(value, float):

        print(
            f"{key}: {value:.4f}"
        )

    else:

        print(
            f"{key}: {value}"
        )


# ============================================================
# Test
# ============================================================

print("\n")
print("=" * 70)
print("TEST RESULTS")
print("=" * 70)


test_start_time = time.time()


test_results = trainer.evaluate(
    eval_dataset=test_dataset
)


test_end_time = time.time()


test_evaluation_time = (
    test_end_time
    -
    test_start_time
)


for key, value in test_results.items():

    if isinstance(value, float):

        print(
            f"{key}: {value:.4f}"
        )

    else:

        print(
            f"{key}: {value}"
        )


print(
    f"\nTest evaluation time: "
    f"{test_evaluation_time:.2f} seconds"
)


# ============================================================
# Save model
# ============================================================

print("\n" + "=" * 70)
print("SAVING TINYBERT MODEL")
print("=" * 70)


trainer.save_model(
    OUTPUT_DIR
)


tokenizer.save_pretrained(
    OUTPUT_DIR
)


# ============================================================
# Save label mapping
# ============================================================

with open(
    os.path.join(
        OUTPUT_DIR,
        "label_mapping.json"
    ),
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        {
            "label2id": label2id,
            "id2label": id2label
        },
        f,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# Save model information
# ============================================================

model_information = {

    "model_name":
        MODEL_NAME,

    "total_parameters":
        total_parameters,

    "trainable_parameters":
        trainable_parameters,

    "number_of_classes":
        len(label2id),

    "max_length":
        MAX_LENGTH,

    "batch_size":
        BATCH_SIZE,

    "eval_batch_size":
        EVAL_BATCH_SIZE,

    "epochs":
        EPOCHS,

    "learning_rate":
        LEARNING_RATE,

    "seed":
        SEED,

    "training_time_seconds":
        training_time,

    "training_time_minutes":
        training_time / 60,

    "test_evaluation_time_seconds":
        test_evaluation_time
}


with open(
    os.path.join(
        OUTPUT_DIR,
        "model_information.json"
    ),
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        model_information,
        f,
        indent=4
    )


# ============================================================
# Save results
# ============================================================

results_summary = {

    "model":
        "TinyBERT",

    "model_name":
        MODEL_NAME,

    "accuracy":
        test_results.get(
            "eval_accuracy"
        ),

    "precision_weighted":
        test_results.get(
            "eval_precision_weighted"
        ),

    "recall_weighted":
        test_results.get(
            "eval_recall_weighted"
        ),

    "f1_weighted":
        test_results.get(
            "eval_f1_weighted"
        ),

    "precision_macro":
        test_results.get(
            "eval_precision_macro"
        ),

    "recall_macro":
        test_results.get(
            "eval_recall_macro"
        ),

    "f1_macro":
        test_results.get(
            "eval_f1_macro"
        ),

    "training_time_seconds":
        training_time,

    "training_time_minutes":
        training_time / 60,

    "test_evaluation_time_seconds":
        test_evaluation_time,

    "total_parameters":
        total_parameters,

    "trainable_parameters":
        trainable_parameters,

    "number_of_classes":
        len(label2id)
}


with open(
    os.path.join(
        OUTPUT_DIR,
        "results_summary.json"
    ),
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results_summary,
        f,
        indent=4
    )


# ============================================================
# Final output
# ============================================================

print("\n")
print("=" * 70)
print("TINYBERT TRAINING COMPLETE")
print("=" * 70)


print(
    "Model saved to:"
)

print(
    OUTPUT_DIR
)


print(
    "\nTraining time:"
)

print(
    f"{training_time / 60:.2f} minutes"
)


print(
    "\nNumber of parameters:"
)

print(
    f"{total_parameters:,}"
)


print(
    "\nTest Accuracy:"
)

print(
    f"{test_results.get('eval_accuracy', 0):.4f}"
)


print(
    "\nTest Macro F1:"
)

print(
    f"{test_results.get('eval_f1_macro', 0):.4f}"
)


print(
    "\nTest Weighted F1:"
)

print(
    f"{test_results.get('eval_f1_weighted', 0):.4f}"
)


print("\n" + "=" * 70)
print("DONE")
print("=" * 70)

