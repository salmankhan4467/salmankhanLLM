import os
import pandas as pd


# ============================================================
# Configuration
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

INPUT_FILE = os.path.join(
    BASE_DIR,
    "cybersecurity_text.csv"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "cybersecurity_text_clean.csv"
)

REQUIRED_COLUMNS = [
    "text",
    "domain",
    "label"
]


# ============================================================
# Load dataset
# ============================================================

print("=" * 70)
print("LOADING DATASET")
print("=" * 70)

print("Input:", INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

print("Original shape:", df.shape)


# ============================================================
# Validate columns
# ============================================================

print("\nChecking columns...")

missing_columns = (
    set(REQUIRED_COLUMNS)
    - set(df.columns)
)

if missing_columns:

    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Keep only required columns
df = df[REQUIRED_COLUMNS].copy()


# ============================================================
# Initial statistics
# ============================================================

print("\n" + "=" * 70)
print("INITIAL STATISTICS")
print("=" * 70)

print("Total rows:", len(df))

print(
    "Unique text values:",
    df["text"].nunique()
)

print(
    "Duplicate text rows:",
    df.duplicated(
        subset=["text"],
        keep=False
    ).sum()
)


# ============================================================
# Clean text
# ============================================================

print("\nCleaning text...")

df["text"] = (
    df["text"]
    .fillna("")
    .astype(str)
    .str.strip()
)

# Normalize multiple whitespace characters
df["text"] = (
    df["text"]
    .str.replace(
        r"\s+",
        " ",
        regex=True
    )
    .str.strip()
)


# ============================================================
# Clean domain
# ============================================================

print("Cleaning domain...")

df["domain"] = (
    df["domain"]
    .fillna("")
    .astype(str)
    .str.strip()
)

df["domain"] = (
    df["domain"]
    .str.replace(
        r"\s+",
        " ",
        regex=True
    )
    .str.strip()
)


# ============================================================
# Clean label
# ============================================================

print("Cleaning labels...")

df["label"] = (
    df["label"]
    .fillna("")
    .astype(str)
    .str.strip()
)

df["label"] = (
    df["label"]
    .str.replace(
        r"\s+",
        " ",
        regex=True
    )
    .str.strip()
)


# ============================================================
# Remove empty rows
# ============================================================

print("\nRemoving empty records...")

before_empty_removal = len(df)

df = df[
    (df["text"] != "") &
    (df["label"] != "")
].copy()

removed_empty = (
    before_empty_removal
    - len(df)
)

print(
    "Removed empty rows:",
    removed_empty
)


# ============================================================
# Detect conflicting duplicate texts
# ============================================================

print("\n" + "=" * 70)
print("CHECKING CONFLICTING DUPLICATES")
print("=" * 70)

label_counts = (
    df
    .groupby("text")["label"]
    .nunique()
)

conflicting_texts = label_counts[
    label_counts > 1
]

print(
    "Texts appearing with multiple labels:",
    len(conflicting_texts)
)


# ============================================================
# Save conflicting records
# ============================================================

if len(conflicting_texts) > 0:

    conflict_df = df[
        df["text"].isin(
            conflicting_texts.index
        )
    ].copy()

    conflict_file = os.path.join(
        BASE_DIR,
        "conflicting_duplicates.csv"
    )

    conflict_df.to_csv(
        conflict_file,
        index=False
    )

    print(
        "Conflicting records saved to:"
    )

    print(conflict_file)

    print(
        "\nWARNING:"
    )

    print(
        "The same text has multiple labels."
    )

    print(
        "These records should be investigated."
    )

else:

    print(
        "No conflicting duplicate texts found."
    )


# ============================================================
# Remove exact duplicate texts
# ============================================================

print("\n" + "=" * 70)
print("REMOVING EXACT DUPLICATES")
print("=" * 70)

before_duplicates = len(df)

duplicate_rows = df.duplicated(
    subset=["text"],
    keep="first"
).sum()

print(
    "Duplicate rows to remove:",
    duplicate_rows
)

df = df.drop_duplicates(
    subset=["text"],
    keep="first"
).reset_index(drop=True)

removed_duplicates = (
    before_duplicates
    - len(df)
)

print(
    "Removed:",
    removed_duplicates
)


# ============================================================
# Final duplicate check
# ============================================================

remaining_duplicates = df.duplicated(
    subset=["text"]
).sum()

print(
    "Remaining duplicate texts:",
    remaining_duplicates
)

if remaining_duplicates != 0:

    raise ValueError(
        "Duplicate removal failed."
    )


# ============================================================
# Remove completely duplicated rows
# ============================================================

df = df.drop_duplicates(
    keep="first"
).reset_index(drop=True)


# ============================================================
# Shuffle
# ============================================================

print("\nShuffling dataset...")

df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


# ============================================================
# Final statistics
# ============================================================

print("\n" + "=" * 70)
print("FINAL DATASET STATISTICS")
print("=" * 70)

print(
    "Original rows:",
    before_empty_removal
)

print(
    "Final rows:",
    len(df)
)

print(
    "Rows removed:",
    before_empty_removal - len(df)
)

print(
    "Unique texts:",
    df["text"].nunique()
)

print(
    "Duplicate texts:",
    df.duplicated(
        subset=["text"]
    ).sum()
)


# ============================================================
# Domain distribution
# ============================================================

print("\n" + "=" * 70)
print("DOMAIN DISTRIBUTION")
print("=" * 70)

print(
    df["domain"]
    .value_counts()
)


# ============================================================
# Label distribution
# ============================================================

print("\n" + "=" * 70)
print("LABEL DISTRIBUTION")
print("=" * 70)

print(
    df["label"]
    .value_counts()
)


# ============================================================
# Domain + label distribution
# ============================================================

print("\n" + "=" * 70)
print("DOMAIN + LABEL DISTRIBUTION")
print("=" * 70)

domain_label_counts = (
    df
    .groupby(
        ["domain", "label"]
    )
    .size()
    .sort_values(
        ascending=False
    )
)

print(
    domain_label_counts
)


# ============================================================
# Save domain + label statistics
# ============================================================

distribution_file = os.path.join(
    BASE_DIR,
    "clean_dataset_distribution.csv"
)

domain_label_counts.to_csv(
    distribution_file
)


# ============================================================
# Save cleaned dataset
# ============================================================

print("\n" + "=" * 70)
print("SAVING CLEAN DATASET")
print("=" * 70)

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    "Clean dataset saved to:"
)

print(OUTPUT_FILE)


# ============================================================
# Final verification
# ============================================================

print("\n" + "=" * 70)
print("CLEANING COMPLETE")
print("=" * 70)

print(
    "Final samples:",
    len(df)
)

print(
    "Final unique texts:",
    df["text"].nunique()
)

print(
    "Final duplicate texts:",
    df.duplicated(
        subset=["text"]
    ).sum()
)

print(
    "Final labels:",
    df["label"].nunique()
)

print(
    "\nOutput file:"
)

print(OUTPUT_FILE)
