import numpy as np
import pandas as pd
from src.model_data import (CATEGORICAL, apply_frequency_maps, fit_categories,
                            fit_frequency_maps, to_category)


def test_frequency_learned_from_train_only():
    train = pd.DataFrame({"P_emaildomain": ["gmail.com", "gmail.com", "yahoo.com", None]})
    valid = pd.DataFrame({"P_emaildomain": ["gmail.com", "new-domain.com"]})
    maps = fit_frequency_maps(train, cols=["P_emaildomain"])
    out = apply_frequency_maps(valid, maps)
    assert out["P_emaildomain_freq"].tolist() == [0.5, 0.0]  # unseen in train -> 0


def test_categories_learned_from_train_only():
    train = pd.DataFrame({c: ["a", "b", None] for c in CATEGORICAL})
    cats = fit_categories(train)
    assert cats["ProductCD"] == ["a", "b"]
    valid_col = to_category(pd.Series(["a", "z"]), cats["ProductCD"])
    assert pd.isna(valid_col[1])  # "z" never seen in train -> treated as missing
