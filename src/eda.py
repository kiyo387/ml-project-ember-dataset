from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = Path("reports/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv("data/processed/train.csv")
num_df = df.select_dtypes(include="number")
features = num_df.drop(columns=["label"])

corr_y = num_df.corr()["label"].drop("label")
corr_y = corr_y.reindex(corr_y.abs().sort_values(ascending=False).index)

print("=== Top 10 target correlations (Pearson) ===")
print(corr_y.head(10).round(4).to_string())

cm = features.corr()
pairs = sorted(
    [
        (abs(cm.iloc[i, j]), cm.iloc[i, j], cm.columns[i], cm.columns[j])
        for i in range(len(cm.columns))
        for j in range(i + 1, len(cm.columns))
        if abs(cm.iloc[i, j]) >= 0.7
    ],
    reverse=True,
)
print("\n=== Feature-feature pairs with |r| >= 0.7 ===")
for _, r, a, b in pairs:
    print(f"{r:+.4f}  {a} <-> {b}")

# 1. Target correlations
top = corr_y.head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(8.5, 5))
colors = ["#d64545" if v > 0 else "#3b7dd8" for v in top.values]
ax.barh(top.index, top.values, color=colors)
ax.axvline(0, color="#333", linewidth=0.8)
ax.set_xlabel("Pearson correlation with label (1 = malicious)")
ax.set_title("has_tls (+0.49), entropy (+0.37) and minor_linker_version (+0.34) lead target correlations")
fig.tight_layout()
fig.savefig(OUT_DIR / "01_target_correlations.png", dpi=140)
plt.close(fig)

# 2. Feature-feature correlation heatmap (key + collinear columns)
heat_cols = [
    "has_tls", "entropy", "optional.minor_linker_version", "has_resources", "has_debug",
    "numstrings", "size", "MZ",
    "optional.major_image_version", "optional.minor_image_version",
    "optional.sizeof_heap_commit",
    "optional.major_operating_system_version", "optional.major_subsystem_version",
]
sub_cm = features[heat_cols].corr()
short = [c.replace("optional.", "opt.").replace("operating_system", "os") for c in heat_cols]
fig, ax = plt.subplots(figsize=(8.5, 7))
im = ax.imshow(sub_cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(short)), short, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(short)), short, fontsize=8)
for i in range(len(short)):
    for j in range(len(short)):
        v = sub_cm.iloc[i, j]
        if i != j and abs(v) >= 0.7:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white", fontweight="bold")
fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
ax.set_title("Image versions (r=0.97) and numstrings vs size (r=0.92) are strongly collinear")
fig.tight_layout()
fig.savefig(OUT_DIR / "02_feature_corr_heatmap.png", dpi=140)
plt.close(fig)

# 3. Entropy distribution by class
ben = df.loc[df["label"] == 0, "entropy"]
mal = df.loc[df["label"] == 1, "entropy"]
fig, ax = plt.subplots(figsize=(8, 4.5))
bins = np.linspace(0, 8, 41)
ax.hist(ben, bins=bins, alpha=0.55, label=f"Benign (median {ben.median():.2f})", color="#3b7dd8", density=True)
ax.hist(mal, bins=bins, alpha=0.55, label=f"Malicious (median {mal.median():.2f})", color="#d64545", density=True)
ax.axvline(ben.median(), color="#1f4e8c", linestyle="--", linewidth=1.2)
ax.axvline(mal.median(), color="#962323", linestyle="--", linewidth=1.2)
ax.set_xlabel("PE file entropy")
ax.set_ylabel("Density")
ax.set_title(f"Malicious files show higher entropy (median {mal.median():.2f} vs {ben.median():.2f} for benign)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "03_entropy_by_label.png", dpi=140)
plt.close(fig)

# 4. TLS malicious rate & dll_characteristics missingness
tls_rate = df.groupby("has_tls")["label"].mean() * 100
miss_rate = df.groupby("label")["optional.dll_characteristics"].apply(lambda s: s.isna().mean() * 100)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 4.2))
b1 = ax1.bar(["has_tls = 0", "has_tls = 1"], [tls_rate[0], tls_rate[1]], color=["#3b7dd8", "#d64545"])
ax1.set_ylim(0, 105)
ax1.set_ylabel("Malicious rate (%)")
ax1.bar_label(b1, fmt="%.1f%%", padding=3)
ax1.set_title("Malicious rate by has_tls")

b2 = ax2.bar(["Benign (0)", "Malicious (1)"], [miss_rate[0], miss_rate[1]], color=["#3b7dd8", "#d64545"])
ax2.set_ylim(0, 65)
ax2.set_ylabel("Missing rate (%)")
ax2.bar_label(b2, fmt="%.1f%%", padding=3)
ax2.set_title("Missing dll_characteristics by class")

fig.suptitle("Files with TLS are 86.9% malicious; missing dll_characteristics skews malicious (+5.7 pts)", y=0.98)
fig.tight_layout()
fig.savefig(OUT_DIR / "04_tls_and_missingness.png", dpi=140)
plt.close(fig)

print(f"\nSaved 4 plots to {OUT_DIR}")
