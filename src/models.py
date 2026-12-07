"""The three model families we compare on Day 5."""
import numpy as np
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.model_data import CATEGORICAL


def _signed_log(x):
    # shrinks huge values (C columns go up to thousands) so linear models cope
    return np.sign(x) * np.log1p(np.abs(x))


def _linear_preprocessor(X):
    numeric = [c for c in X.columns if c not in CATEGORICAL]
    num_pipe = make_pipeline(
        SimpleImputer(strategy="median"),             # fill missing numbers with the train median
        FunctionTransformer(_signed_log),
        StandardScaler(),                             # put all columns on the same scale
    )
    cat_pipe = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="MISSING"),
        OneHotEncoder(handle_unknown="ignore", min_frequency=50),
    )
    return ColumnTransformer([("num", num_pipe, numeric), ("cat", cat_pipe, CATEGORICAL)])


def _as_text(X):
    X = X.copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype(object)
    return X


def train_logreg(X, y, balanced=True):
    model = Pipeline([
        ("prep", _linear_preprocessor(X)),
        ("lr", LogisticRegression(max_iter=1000, class_weight="balanced" if balanced else None)),
    ])
    model.fit(_as_text(X), y)
    return model


def score_logreg(model, X):
    return model.predict_proba(_as_text(X))[:, 1]


def train_lgbm(X_tr, y_tr, X_va, y_va, scale_pos_weight=1.0, seed=42):
    model = lgb.LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=64,
        min_child_samples=100,
        subsample=0.8, subsample_freq=1,     # each tree sees 80% of rows
        colsample_bytree=0.5,                # ... and 50% of columns
        scale_pos_weight=scale_pos_weight,   # >1 = frauds count more in training
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(100, verbose=False)],  # stop when valid PR-AUC stops improving
    )
    return model


def score_lgbm(model, X):
    return model.predict_proba(X)[:, 1]


def train_iforest(X, seed=42):
    """Unsupervised: never sees the labels. Learns what 'normal' looks like
    and scores how unusual each payment is."""
    model = Pipeline([
        ("prep", _linear_preprocessor(X)),
        ("iso", IsolationForest(n_estimators=300, max_samples=4096, random_state=seed, n_jobs=-1)),
    ])
    model.fit(_as_text(X))
    return model


def score_iforest(model, X):
    # score_samples: higher = more normal, so flip the sign -> higher = more suspicious
    return -model.score_samples(_as_text(X))


def undersample(X, y, normal_per_fraud=5, seed=42):
    """Keep every fraud, plus `normal_per_fraud` random normal payments per fraud."""
    rng = np.random.default_rng(seed)
    fraud_idx = np.flatnonzero(y == 1)
    normal_idx = np.flatnonzero(y == 0)
    n_keep = min(len(normal_idx), normal_per_fraud * len(fraud_idx))
    keep = np.sort(np.concatenate([fraud_idx, rng.choice(normal_idx, n_keep, replace=False)]))
    return X.iloc[keep], y[keep]
