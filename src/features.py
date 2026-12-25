import numpy as np
import pandas as pd


def add_eda_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["dll_characteristics_missing"] = out["optional.dll_characteristics"].isna().astype(int)
    denom = out["size"].fillna(0).clip(lower=0) + 1.0
    out["vsize_to_size"] = out["vsize"] / denom
    out["strings_per_byte"] = out["numstrings"] / denom
    for col in ("size", "vsize", "printables"):
        out[f"log_{col}"] = np.log1p(out[col].clip(lower=0))
    return out
