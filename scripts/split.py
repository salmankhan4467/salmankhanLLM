import os
import pandas as pd

from sklearn.model_selection import train_test_split


# ============================================================
# Configuration
# ============================================================

SEED = 42

TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10


# ============================================================
# Paths
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

# IMPORTANT:
# Use the CLEANED dataset
INPUT_FILE = os.path.join(
    BASE_DIR,
    "cybersecurity_text_clean.csv"
)

TRAIN_FILE = os.path.join(
    BASE_DIR,
    "train.csv"
)

VALIDATION_FILE = os.path.join(
    BASE_DIR,
    "validation.csv"
)

TEST_FILE = os.path.join(
    BASE_DIR,
    "test.csv"
)


# ============================================================
# Load dataset
# ============================================================

print("=" * 70)
print("LOADING CLEAN DATASET")
print("=" * 70)

print("Input:", INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

print(
    f"Total samples: {len(df):,}"
)

print(
    "Columns:",
    df.columns.tolist()
)


# ============================================================
# Validate columns
# ============================================================

REQUIRED_COLUMNS = [
    "text",
    "domain",
    "label"
]

missing_columns = (
    set(REQUIRED_COLUMNS)
    - set(df.columns)
)

if missing_columns:

    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

df = df[
    REQUIRED_COLUMNS
].copy()


# ============================================================
# Validate missing values
# ============================================================

print("\n" + "=" * 70)
print("VALIDATING DATA")
print("=" * 70)

print(
    "Missing text:",
    df["text"].isna().sum()
)

print(
    "Missing domain:",
    df["domain"].isna().sum()
)

print(
    "Missing label:",
    df["label"].isna().sum()
)


if df["text"].isna().any():
    raise ValueError(
        "Dataset contains missing text values."
    )

if df["domain"].isna().any():
    raise ValueError(
        "Dataset contains missing domain values."
    )

if df["label"].isna().any():
    raise ValueError(
        "Dataset contains missing label values."
    )


# ============================================================
# Validate duplicate texts
# ============================================================

print("\nChecking duplicate texts...")

duplicate_count = df.duplicated(
    subset=["text"]
).sum()

print(
    "Duplicate texts:",
    duplicate_count
)

if duplicate_count > 0:

    raise ValueError(
        "Duplicate texts found in cleaned dataset. "
        "Run the cleaning script again."
    )


# ============================================================
# Create stratification key
# ============================================================
#
# We stratify by domain + label.
#
# Example:
#
# network_Normal_HTTP
# network_SQL_Injection
# malware_Emotet
# malware_Ryuk
#
# This keeps both domain and class distributions
# approximately consistent across the splits.
#
# ============================================================

df["stratify_key"] = (
    df["domain"].astype(str)
    + "___"
    + df["label"].astype(str)
)


# ============================================================
# Check stratification groups
# ============================================================

print("\n" + "=" * 70)
print("STRATIFICATION GROUPS")
print("=" * 70)

stratify_counts = (
    df["stratify_key"]
    .value_counts()
    .sort_values()
)

print(
    stratify_counts
)

# Every group needs enough samples for a 3-way split.
#
# With your dataset, even Ragnar has 133 samples,
# so this should be safe.
#

if stratify_counts.min() < 3:

    raise ValueError(
        "At least one domain+label group has fewer "
        "than 3 samples. Stratified 80/10/10 split "
        "cannot be safely performed."
    )


# ============================================================
# FIRST SPLIT
#
# 80% Train
# 20% Temporary
# ============================================================

print("\n" + "=" * 70)
print("CREATING TRAIN / TEMPORARY SPLIT")
print("=" * 70)

train_df, temp_df = train_test_split(

    df,

    test_size=(
        VALIDATION_RATIO
        + TEST_RATIO
    ),

    random_state=SEED,

    stratify=df["stratify_key"]
)


print(
    f"Train samples: {len(train_df):,}"
)

print(
    f"Temporary samples: {len(temp_df):,}"
)


# ============================================================
# SECOND SPLIT
#
# Temporary:
#
# 50% Validation
# 50% Test
#
# Therefore:
#
# Train      = 80%
# Validation = 10%
# Test       = 10%
# ============================================================

print("\n" + "=" * 70)
print("CREATING VALIDATION / TEST SPLIT")
print("=" * 70)

validation_df, test_df = train_test_split(

    temp_df,

    test_size=0.50,

    random_state=SEED,

    stratify=temp_df["stratify_key"]
)


# ============================================================
# Remove helper column
# ============================================================

train_df = train_df.drop(
    columns=["stratify_key"]
)

validation_df = validation_df.drop(
    columns=["stratify_key"]
)

test_df = test_df.drop(
    columns=["stratify_key"]
)


# ============================================================
# Reset indexes
# ============================================================

train_df = train_df.reset_index(
    drop=True
)

validation_df = validation_df.reset_index(
    drop=True
)

test_df = test_df.reset_index(
    drop=True
)


# ============================================================
# Shuffle each split
# ============================================================

train_df = train_df.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

validation_df = validation_df.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

test_df = test_df.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)


# ============================================================
# Verify total number of samples
# ============================================================

total_after_split = (
    len(train_df)
    + len(validation_df)
    + len(test_df)
)

print("\n" + "=" * 70)
print("SPLIT SIZE VERIFICATION")
print("=" * 70)

print(
    f"Original: {len(df):,}"
)

print(
    f"Train: {len(train_df):,}"
)

print(
    f"Validation: {len(validation_df):,}"
)

print(
    f"Test: {len(test_df):,}"
)

print(
    f"Combined: {total_after_split:,}"
)

if total_after_split != len(df):

    raise ValueError(
        "Split sizes do not add up to original dataset."
    )


# ============================================================
# Verify exact text overlap
# ============================================================

print("\n" + "=" * 70)
print("CHECKING DATA LEAKAGE")
print("=" * 70)


train_texts = set(
    train_df["text"]
)

validation_texts = set(
    validation_df["text"]
)

test_texts = set(
    test_df["text"]
)


# Train ↔ Validation
train_val_overlap = (
    train_texts
    & validation_texts
)

# Train ↔ Test
train_test_overlap = (
    train_texts
    & test_texts
)

# Validation ↔ Test
val_test_overlap = (
    validation_texts
    & test_texts
)


print(
    "Train / Validation overlap:",
    len(train_val_overlap)
)

print(
    "Train / Test overlap:",
    len(train_test_overlap)
)

print(
    "Validation / Test overlap:",
    len(val_test_overlap)
)


if len(train_val_overlap) > 0:

    raise ValueError(
        "DATA LEAKAGE: Train/Validation text overlap detected."
    )

if len(train_test_overlap) > 0:

    raise ValueError(
        "DATA LEAKAGE: Train/Test text overlap detected."
    )

if len(val_test_overlap) > 0:

    raise ValueError(
        "DATA LEAKAGE: Validation/Test text overlap detected."
    )


print("\nNo exact text leakage detected.")


# ============================================================
# Check all labels are represented
# ============================================================

print("\n" + "=" * 70)
print("CHECKING LABEL COVERAGE")
print("=" * 70)

all_labels = set(
    df["label"].unique()
)

train_labels = set(
    train_df["label"].unique()
)

validation_labels = set(
    validation_df["label"].unique()
)

test_labels = set(
    test_df["label"].unique()
)


missing_train = (
    all_labels
    - train_labels
)

missing_validation = (
    all_labels
    - validation_labels
)

missing_test = (
    all_labels
    - test_labels
)


print(
    "Total labels:",
    len(all_labels)
)

print(
    "Train labels:",
    len(train_labels)
)

print(
    "Validation labels:",
    len(validation_labels)
)

print(
    "Test labels:",
    len(test_labels)
)


if missing_train:

    print(
        "Missing from train:",
        missing_train
    )

if missing_validation:

    print(
        "Missing from validation:",
        missing_validation
    )

if missing_test:

    print(
        "Missing from test:",
        missing_test
    )

if (
    missing_train
    or missing_validation
    or missing_test
):

    raise ValueError(
        "One or more labels are missing from a split."
    )

print(
    "All labels are present in all splits."
)


# ============================================================
# Save datasets
# ============================================================

print("\n" + "=" * 70)
print("SAVING DATASETS")
print("=" * 70)

train_df.to_csv(
    TRAIN_FILE,
    index=False
)

validation_df.to_csv(
    VALIDATION_FILE,
    index=False
)

test_df.to_csv(
    TEST_FILE,
    index=False
)

print(
    "Train:",
    TRAIN_FILE
)

print(
    "Validation:",
    VALIDATION_FILE
)

print(
    "Test:",
    TEST_FILE
)


# ============================================================
# Overall split statistics
# ============================================================

print("\n" + "=" * 70)
print("FINAL SPLIT STATISTICS")
print("=" * 70)

total = len(df)

print(
    f"Total      : {total:,}"
)

print(
    f"Train      : {len(train_df):,} "
    f"({len(train_df) / total * 100:.2f}%)"
)

print(
    f"Validation : {len(validation_df):,} "
    f"({len(validation_df) / total * 100:.2f}%)"
)

print(
    f"Test       : {len(test_df):,} "
    f"({len(test_df) / total * 100:.2f}%)"
)


# ============================================================
# Domain distribution
# ============================================================

print("\n" + "=" * 70)
print("DOMAIN DISTRIBUTION")
print("=" * 70)

domain_table = pd.DataFrame({

    "Train": train_df["domain"].value_counts(),

    "Validation": validation_df["domain"].value_counts(),

    "Test": test_df["domain"].value_counts()

}).fillna(0).astype(int)

print(domain_table)


# ============================================================
# Label distribution
# ============================================================

print("\n" + "=" * 70)
print("LABEL DISTRIBUTION")
print("=" * 70)

label_table = pd.DataFrame({

    "Train": train_df["label"].value_counts(),

    "Validation": validation_df["label"].value_counts(),

    "Test": test_df["label"].value_counts()

}).fillna(0).astype(int)

print(label_table)


# ============================================================
# Label distribution percentages
# ============================================================

print("\n" + "=" * 70)
print("LABEL DISTRIBUTION (%)")
print("=" * 70)

label_percentage_table = pd.DataFrame({

    "Train %":
        train_df["label"]
        .value_counts(normalize=True)
        .mul(100),

    "Validation %":
        validation_df["label"]
        .value_counts(normalize=True)
        .mul(100),

    "Test %":
        test_df["label"]
        .value_counts(normalize=True)
        .mul(100)

}).fillna(0)

print(
    label_percentage_table.round(3)
)


# ============================================================
# Final verification
# ============================================================

print("\n" + "=" * 70)
print("SPLIT COMPLETE")
print("=" * 70)

print(
    "✓ Clean dataset used"
)

print(
    "✓ 80/10/10 split created"
)

print(
    "✓ Stratified by domain + label"
)

print(
    "✓ No exact text overlap"
)

print(
    "✓ All labels present in all splits"
)

print(
    "✓ Files saved successfully"
)

print("\nReady for model training.")
