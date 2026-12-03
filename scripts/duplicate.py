import pandas as pd

train = pd.read_csv("train.csv")
val = pd.read_csv("validation.csv")
test = pd.read_csv("test.csv")


def check_overlap(name, a, b):
    overlap = len(a & b)
    print(f"{name}: {overlap}")


print("=" * 60)
print("EXACT TEXT OVERLAP")
print("=" * 60)

train_text = set(train["text"].fillna("").astype(str))
val_text = set(val["text"].fillna("").astype(str))
test_text = set(test["text"].fillna("").astype(str))

check_overlap("Train/Test", train_text, test_text)
check_overlap("Train/Validation", train_text, val_text)
check_overlap("Validation/Test", val_text, test_text)


print()
print("=" * 60)
print("DOMAIN OVERLAP")
print("=" * 60)

train_domain = set(train["domain"].fillna("").astype(str))
val_domain = set(val["domain"].fillna("").astype(str))
test_domain = set(test["domain"].fillna("").astype(str))

check_overlap("Train/Test", train_domain, test_domain)
check_overlap("Train/Validation", train_domain, val_domain)
check_overlap("Validation/Test", val_domain, test_domain)


print()
print("=" * 60)
print("TEXT + DOMAIN OVERLAP")
print("=" * 60)

train_pair = set(
    zip(
        train["text"].fillna("").astype(str),
        train["domain"].fillna("").astype(str)
    )
)

val_pair = set(
    zip(
        val["text"].fillna("").astype(str),
        val["domain"].fillna("").astype(str)
    )
)

test_pair = set(
    zip(
        test["text"].fillna("").astype(str),
        test["domain"].fillna("").astype(str)
    )
)

check_overlap("Train/Test", train_pair, test_pair)
check_overlap("Train/Validation", train_pair, val_pair)
check_overlap("Validation/Test", val_pair, test_pair)


print()
print("=" * 60)
print("DATASET SIZES")
print("=" * 60)

print("Train:", len(train))
print("Validation:", len(val))
print("Test:", len(test))


print()
print("=" * 60)
print("UNIQUE DOMAINS")
print("=" * 60)

print("Train:", train["domain"].nunique())
print("Validation:", val["domain"].nunique())
print("Test:", test["domain"].nunique())
