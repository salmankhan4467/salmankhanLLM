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

DATA_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "network"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "datasets",
    "network_text.csv"
)

print("Data directory:", DATA_DIR)
print("Output file:", OUTPUT_FILE)


# ============================================================
# File groups
# ============================================================

NORMAL_FILES = [
    "http_normal_traffic",
    "rtp_normal_traffic",
    "udp_normal_traffic",
]

ATTACK_FILES = [
    "backdoor_attack_data",
    "ddos_http_flood_attack_data",
    "mitm_attack_data",
    "os_fingerprinting_attack",
    "port_scanning_attack_data",
    "ransomware_attack_data",
    "sql_injection_attack_data",
    "uploading_attack_data",
    "xss_attack_data",
]


# ============================================================
# Find CSV file
# ============================================================

def find_file(name):
    path = os.path.join(DATA_DIR, name)

    if os.path.exists(path):
        return path

    if os.path.exists(path + ".csv"):
        return path + ".csv"

    raise FileNotFoundError(
        f"File not found: {name}"
    )


# ============================================================
# Process file
# ============================================================

def process_file(filename, label_column):

    filepath = find_file(filename)

    print(f"\nReading: {os.path.basename(filepath)}")

    df = pd.read_csv(filepath)

    # Clean column names
    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
    )

    # Check columns
    required = ["payload", label_column]

    for column in required:
        if column not in df.columns:
            raise ValueError(
                f"{os.path.basename(filepath)} "
                f"does not contain '{column}'"
            )

    # Create unified format
    result = pd.DataFrame({
        "text": df["payload"].fillna("").astype(str),

        "domain": "network",

        "label": df[label_column]
            .fillna("")
            .astype(str)
            .str.strip()
    })

    # Remove empty payloads
    result = result[
        result["text"].str.strip() != ""
    ]

    # Remove empty labels
    result = result[
        result["label"].str.strip() != ""
    ]

    print(
        f"Samples: {len(result):,}"
    )

    print(
        "Labels:",
        result["label"].nunique()
    )

    return result


# ============================================================
# Process all files
# ============================================================

datasets = []


# ------------------------------------------------------------
# Normal traffic
# ------------------------------------------------------------

for filename in NORMAL_FILES:

    df = process_file(
        filename,
        "traffic_type"
    )

    datasets.append(df)


# ------------------------------------------------------------
# Attacks
# ------------------------------------------------------------

for filename in ATTACK_FILES:

    df = process_file(
        filename,
        "attack_type"
    )

    datasets.append(df)


# ============================================================
# Merge
# ============================================================

print("\nMerging datasets...")

final_df = pd.concat(
    datasets,
    ignore_index=True
)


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
print("DONE")
print("========================================")

print("Output:", OUTPUT_FILE)
print("Total samples:", len(final_df))
print("Columns:", final_df.columns.tolist())

print("\nLabel distribution:")
print(
    final_df["label"]
    .value_counts()
)

print("\nDomain distribution:")
print(
    final_df["domain"]
    .value_counts()
)
