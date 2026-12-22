import pandas as pd
from sklearn.model_selection import train_test_split
USE_COLS = [
    "label", "numstrings", "avlength", "printables", "entropy",
    "paths", "urls", "registry", "MZ", "size", "vsize",
    "has_debug", "exports_counts", "imports_counts", "has_relocations",
    "has_resources", "has_signature", "has_tls", "symbols",
    "coff.machine", "coff.characteristics",
    "optional.subsystem", "optional.dll_characteristics", "optional.magic",
    "optional.major_image_version", "optional.minor_image_version",
    "optional.major_linker_version", "optional.minor_linker_version",
    "optional.major_operating_system_version", "optional.minor_operating_system_version",
    "optional.major_subsystem_version", "optional.minor_subsystem_version",
    "optional.sizeof_code", "optional.sizeof_headers", "optional.sizeof_heap_commit",
]
PER_CLASS = 10_000
buckets = {0: [], 1: []}
counts = {0: 0, 1: 0}

for chunk in pd.read_csv("train_features.csv", usecols=USE_COLS, chunksize=25_000):
    for label in (0, 1):
        need = PER_CLASS - counts[label]
        if need > 0:
            part = chunk[chunk["label"] == label].head(need)
            if len(part):
                buckets[label].append(part)
                counts[label] += len(part)
    if counts[0] >= PER_CLASS and counts[1] >= PER_CLASS:
        break

df = pd.concat(buckets[0] + buckets[1], ignore_index=True)

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
train_df.to_csv("data/processed/train.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)
print("Saved train:", train_df.shape, "test:", test_df.shape)
print("Train label distribution:\n", train_df["label"].value_counts(normalize=True))
