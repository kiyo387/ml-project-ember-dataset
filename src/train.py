import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "label"
SCORING = "roc_auc"
SEED = 42


def add_eda_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["dll_characteristics_missing"] = out["optional.dll_characteristics"].isna().astype(int)
    denom = out["size"].fillna(0).clip(lower=0) + 1.0
    out["vsize_to_size"] = out["vsize"] / denom
    out["strings_per_byte"] = out["numstrings"] / denom
    for col in ("size", "vsize", "printables"):
        out[f"log_{col}"] = np.log1p(out[col].clip(lower=0))
    return out


train_df = pd.read_csv("data/processed/train.csv")
y_train = train_df[TARGET]
X_train = train_df.drop(columns=[TARGET])

# Infer column types after the stateless feature step
sample_X = add_eda_features(X_train.head(5))
num_cols = sample_X.select_dtypes(include="number").columns.tolist()
cat_cols = sample_X.select_dtypes(exclude="number").columns.tolist()


def make_preprocessor(scale_num: bool) -> ColumnTransformer:
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_num:
        num_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_cols),
    ])


def make_pipeline(model, scale_num: bool = False) -> Pipeline:
    return Pipeline([
        ("features", FunctionTransformer(add_eda_features, validate=False)),
        ("prep", make_preprocessor(scale_num=scale_num)),
        ("model", model),
    ])


candidates = {
    "Dummy": DummyClassifier(strategy="most_frequent"),
    "LogisticRegression (baseline+EDA)": make_pipeline(
        LogisticRegression(max_iter=1000, random_state=SEED), scale_num=True
    ),
    "RandomForest": make_pipeline(
        RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    ),
    "HistGradientBoosting": make_pipeline(
        HistGradientBoostingClassifier(random_state=SEED)
    ),
}

results = {}
for name, pipe in candidates.items():
    scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring=SCORING, n_jobs=-1)
    results[name] = (scores.mean(), scores.std())
    print(f"{name}: CV ROC AUC = {scores.mean():.4f} +/- {scores.std():.4f}")

# Pick the better tree model to tune
best_name = max(
    ("RandomForest", "HistGradientBoosting"),
    key=lambda k: results[k][0],
)
print(f"\nTuning better model: {best_name} (n_iter=25, cv=3)")

if best_name == "HistGradientBoosting":
    param_dist = {
        "model__learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1, 0.15],
        "model__max_iter": [100, 150, 200, 300, 400],
        "model__max_leaf_nodes": [15, 31, 63, 127],
        "model__max_depth": [None, 5, 8, 12, 16],
        "model__min_samples_leaf": [10, 20, 40, 80],
        "model__l2_regularization": [0.0, 0.1, 1.0, 5.0],
    }
else:
    param_dist = {
        "model__n_estimators": [150, 250, 400],
        "model__max_depth": [None, 10, 16, 24, 32],
        "model__min_samples_split": [2, 5, 10, 20],
        "model__min_samples_leaf": [1, 2, 4, 8],
        "model__max_features": ["sqrt", "log2", 0.3, 0.5],
    }

search = RandomizedSearchCV(
    estimator=candidates[best_name],
    param_distributions=param_dist,
    n_iter=25,
    cv=3,
    scoring=SCORING,
    random_state=SEED,
    n_jobs=-1,
)
search.fit(X_train, y_train)
print(f"Best cv=3 ROC AUC: {search.best_score_:.4f}")
print("Best params:", search.best_params_)

# Score tuned model with the same 5-fold CV for an apples-to-apples table
tuned_scores = cross_val_score(search.best_estimator_, X_train, y_train, cv=5, scoring=SCORING, n_jobs=-1)
tuned_label = f"{best_name} (tuned)"
results[tuned_label] = (tuned_scores.mean(), tuned_scores.std())

# Evaluate ONLY the final model on the test set, once
test_df = pd.read_csv("data/processed/test.csv")
y_test = test_df[TARGET]
X_test = test_df.drop(columns=[TARGET])
final_model = search.best_estimator_
final_model.fit(X_train, y_train)
test_proba = final_model.predict_proba(X_test)[:, 1]
test_auc = roc_auc_score(y_test, test_proba)

print("\n| Model | CV Mean (ROC AUC) | CV Std |")
print("|-------|-------------------|--------|")
for name, (mean, std) in results.items():
    print(f"| {name} | {mean:.4f} | {std:.4f} |")
print(f"\nFinal model ({tuned_label}) held-out TEST ROC AUC: {test_auc:.4f}")
