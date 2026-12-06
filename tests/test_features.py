import numpy as np
import pandas as pd
from src.features import build_features


def make_df():
    # card A pays at 0s, 10 min, 2 h, 30 h. Card B pays once at 30 min.
    rows = [
        # TransactionID, TransactionDT, amount, card1
        (1, 0,          100.0, 111),
        (2, 600,         50.0, 111),
        (3, 1800,        20.0, 222),
        (4, 7200,       300.0, 111),
        (5, 30 * 3600,   10.0, 111),
    ]
    df = pd.DataFrame(rows, columns=["TransactionID", "TransactionDT", "TransactionAmt", "card1"])
    for c in ["card2", "card3", "card5", "addr1"]:
        df[c] = 1
    return df


def get(feats, tid, col):
    return feats.loc[feats.TransactionID == tid, col].iloc[0]


def test_hand_checked_values():
    f = build_features(make_df())
    # card A's first payment has no history
    assert get(f, 1, "card_n_before") == 0
    assert get(f, 1, "n_last_1h") == 0
    assert np.isnan(get(f, 1, "secs_since_prev"))
    # payment 2 (10 min later): 1 earlier payment in the last hour
    assert get(f, 2, "card_n_before") == 1
    assert get(f, 2, "n_last_1h") == 1
    assert get(f, 2, "secs_since_prev") == 600
    assert get(f, 2, "card_mean_amt_before") == 100.0
    # payment 4 (2 h): nothing in the last hour, 2 payments in the last 24 h
    assert get(f, 4, "n_last_1h") == 0
    assert get(f, 4, "n_last_24h") == 2
    assert get(f, 4, "card_mean_amt_before") == 75.0
    assert get(f, 4, "amt_vs_card_mean") == 4.0
    # payment 5 (30 h): earlier payments are all more than 24 h ago
    assert get(f, 5, "n_last_24h") == 0
    assert get(f, 5, "card_n_before") == 3
    # card B is separate from card A
    assert get(f, 3, "card_n_before") == 0


def test_no_future_leakage():
    """Removing future payments must not change any feature of past payments."""
    df = make_df()
    full = build_features(df).set_index("TransactionID")
    cut = build_features(df[df.TransactionDT < 7200]).set_index("TransactionID")
    cols = ["card_n_before", "secs_since_prev", "card_mean_amt_before",
            "amt_vs_card_mean", "n_last_1h", "n_last_24h"]
    pd.testing.assert_frame_equal(full.loc[cut.index, cols], cut[cols])


def test_current_payment_not_counted():
    """A card's very first payment must see zero history, even its own amount."""
    f = build_features(make_df())
    first = f.sort_values("TransactionDT").groupby("card_id").head(1)
    assert (first["card_n_before"] == 0).all()
    assert (first["n_last_1h"] == 0).all()
    assert (first["n_last_24h"] == 0).all()
    assert first["card_mean_amt_before"].isna().all()
