import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "label"
SCORING = "roc_auc"

df = pd.read_csv("data/processed/train.csv")
y = df[TARGET]
X = df.drop(columns=[TARGET])

num_cols = X.select_dtypes(include="number").columns
cat_cols = X.select_dtypes(exclude="number").columns

preprocess = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), num_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]), cat_cols),
])

models = {
    "Dummy": DummyClassifier(strategy="most_frequent"),
    "LogisticRegression": Pipeline([
        ("prep", preprocess),
        ("model", LogisticRegression(max_iter=1000)),
    ]),
}

print("| Model | CV Mean (ROC AUC) | CV Std |")
print("|-------|-------------------|--------|")
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5, scoring=SCORING)
    print(f"| {name} | {scores.mean():.4f} | {scores.std():.4f} |")
