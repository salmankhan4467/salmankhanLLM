import os
import pandas as pd

# ============================================================
# Paths
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MALWARE_FILE = os.path.join(
    BASE_DIR,
    "datasets",
    "malware_text.csv"
)

NETWORK_FILE = os.path.join(
    BASE_DIR,
    "datasets",
    "network_text.csv"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "cybersecurity_text.csv"
)

# ============================================================
# Load
# ============================================================

print("Loading malware dataset...")
malware = pd.read_csv(MALWARE_FILE)

print("Loading network dataset...")
network = pd.read_csv(NETWORK_FILE)

# ============================================================
# Validate
# ============================================================

required_columns = [
    "text",
    "domain",
    "label"
]

for name, df in [
    ("malware", malware),
    ("network", network)
]:
    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} dataset missing columns: {missing}"
        )

# Keep only required columns
malware = malware[required_columns]
network = network[required_columns]

# ============================================================
# Merge
# ============================================================

print("Merging...")

final_df = pd.concat(
    [malware, network],
    ignore_index=True
)

# ============================================================
# Clean
# ============================================================

final_df["text"] = (
    final_df["text"]
    .fillna("")
    .astype(str)
    .str.strip()
)

final_df["domain"] = (
    final_df["domain"]
    .fillna("")
    .astype(str)
    .str.strip()
)

final_df["label"] = (
    final_df["label"]
    .fillna("")
    .astype(str)
    .str.strip()
)

# Remove empty records
final_df = final_df[
    (final_df["text"] != "") &
    (final_df["label"] != "")
].copy()

# ============================================================
# Shuffle
# ============================================================

final_df = final_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# ============================================================
# Save
# ============================================================

final_df.to_csv(
    OUTPUT_FILE,
    index=False
)

# ============================================================
# Statistics
# ============================================================

print("\n========================================")
print("MERGE COMPLETE")
print("========================================")

print("Output:", OUTPUT_FILE)
print("Total samples:", len(final_df))

print("\nColumns:")
print(final_df.columns.tolist())

print("\nDomain distribution:")
print(final_df["domain"].value_counts())

print("\nLabel distribution:")
print(final_df["label"].value_counts())

print("\nSamples by domain and label:")
print(
    final_df
    .groupby(["domain", "label"])
    .size()
    .sort_values(ascending=False)
)
