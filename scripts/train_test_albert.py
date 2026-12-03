import os
import json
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

TRAIN_FILE = os.path.join(BASE_DIR, "train.csv")
VAL_FILE = os.path.join(BASE_DIR, "validation.csv")
TEST_FILE = os.path.join(BASE_DIR, "test.csv")

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "albert-base-cybersecurity"
)

MODEL_NAME = "albert-base-v2"

MAX_LENGTH = 512

BATCH_SIZE = int(os.environ.get("ETHAD_BATCH", 8))
EVAL_BATCH_SIZE = 8

EPOCHS = int(os.environ.get("ETHAD_EPOCHS", 50))
LEARNING_RATE = float(os.environ.get("ETHAD_LR", 2e-5))
GRAD_ACCUM = int(os.environ.get("ETHAD_ACCUM", 16))
EARLY_STOP_PATIENCE = int(os.environ.get("ETHAD_PATIENCE", 3))

SEED = 42


# ============================================================
# Device
# ============================================================

print("=" * 60)
print("DEVICE")
print("=" * 60)

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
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
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using:", device)


# ============================================================
# Load CSV files
# ============================================================

print("\nLoading datasets...")

train_df = pd.read_csv(TRAIN_FILE)
val_df = pd.read_csv(VAL_FILE)
test_df = pd.read_csv(TEST_FILE)

print("Train:", train_df.shape)
print("Validation:", val_df.shape)
print("Test:", test_df.shape)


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

    missing = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name}.csv missing columns: {missing}"
        )


# ============================================================
# Clean data
# ============================================================

for df in [
    train_df,
    val_df,
    test_df
]:

    df["text"] = (
        df["text"]
        .fillna("")
        .astype(str)
    )

    df["label"] = (
        df["label"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    df["domain"] = (
        df["domain"]
        .fillna("")
        .astype(str)
        .str.strip()
    )


# ============================================================
# Create global label mapping
# ============================================================

# IMPORTANT:
# Build mapping from ALL datasets so every label has an ID.

all_labels = sorted(
    set(train_df["label"])
    | set(val_df["label"])
    | set(test_df["label"])
)

label2id = {
    label: i
    for i, label in enumerate(all_labels)
}

id2label = {
    i: label
    for label, i in label2id.items()
}

print("\nNumber of classes:", len(label2id))

print("\nLabels:")

for i, label in id2label.items():
    print(f"{i:3d} -> {label}")


# ============================================================
# Convert labels to IDs
# ============================================================

for df in [
    train_df,
    val_df,
    test_df
]:

    df["labels"] = df["label"].map(label2id)

    if df["labels"].isna().any():
        raise ValueError(
            "Found label without numeric mapping."
        )

    df["labels"] = df["labels"].astype(int)


# ============================================================
# Convert pandas → HuggingFace Dataset
# ============================================================

train_dataset = Dataset.from_pandas(
    train_df[
        ["text", "domain", "labels"]
    ],
    preserve_index=False
)

val_dataset = Dataset.from_pandas(
    val_df[
        ["text", "domain", "labels"]
    ],
    preserve_index=False
)

test_dataset = Dataset.from_pandas(
    test_df[
        ["text", "domain", "labels"]
    ],
    preserve_index=False
)


# ============================================================
# Tokenizer
# ============================================================

print("\nLoading ALBERT-base tokenizer...")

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


print("Tokenizing train...")
train_dataset = train_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text", "domain"]
)

print("Tokenizing validation...")
val_dataset = val_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text", "domain"]
)

print("Tokenizing test...")
test_dataset = test_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text", "domain"]
)


# ============================================================
# Dynamic padding
# ============================================================

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)


# ============================================================
# Model
# ============================================================

print("\nLoading ALBERT-base...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(label2id),
    id2label=id2label,
    label2id=label2id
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

    accuracy = accuracy_score(
        labels,
        predictions
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="weighted",
            zero_division=0
        )
    )

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    return {
        "accuracy": accuracy,
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_weighted": f1,
        "precision_macro": macro_precision,
        "recall_macro": macro_recall,
        "f1_macro": macro_f1,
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

    warmup_steps=500,

    weight_decay=0.01,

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

# ============================================================
# Trainer
# ============================================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=val_dataset,

    processing_class=tokenizer,

    data_collator=data_collator,

    compute_metrics=compute_metrics,

    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=EARLY_STOP_PATIENCE
        )
    ],
)


# ============================================================
# Train
# ============================================================

print("\n")
print("=" * 60)
print("STARTING ALBERT-BASE TRAINING")
print("=" * 60)

trainer.train()


# ============================================================
# Validation
# ============================================================

print("\n")
print("=" * 60)
print("VALIDATION RESULTS")
print("=" * 60)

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
print("=" * 60)
print("TEST RESULTS")
print("=" * 60)

test_results = trainer.evaluate(
    eval_dataset=test_dataset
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


# ============================================================
# Save model
# ============================================================

print("\nSaving model...")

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


print("\n")
print("=" * 60)
print("ALBERT-BASE TRAINING COMPLETE")
print("=" * 60)

print("Model saved to:")
print(OUTPUT_DIR)