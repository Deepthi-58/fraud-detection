"""Day 9 tests: graph features must use only the PAST, and only labels that had ARRIVED."""
import numpy as np
import pandas as pd

from src.graph import add_entities, add_entity_features, add_ring_features, known_count

DAY = 86400


def tiny():
    """Three customers. A and B share a phone, B and C share an email+address.
    So all three end up in one ring. A's first payment is a fraud."""
    return pd.DataFrame({
        "TransactionDT": [0, 1 * DAY, 2 * DAY, 20 * DAY, 21 * DAY],
        "uid":           ["A", "B", "C", "C", "A"],
        "DeviceInfo":    ["phone1", "phone1", None, None, "phone1"],
        "P_emaildomain": ["a.com", "x.com", "x.com", "x.com", "a.com"],
        "addr1":         [1.0, 2.0, 2.0, 2.0, 1.0],
        "card1": [10, 11, 12, 12, 10], "card2": [1, 1, 1, 1, 1], "card3": [150] * 5,
        "card5": [1, 2, 3, 3, 1], "card4": ["visa"] * 5, "card6": ["debit"] * 5,
        "isFraud":       [1, 0, 0, 0, 0],
    }, index=[10, 11, 12, 13, 14])


def build(df, delay=14, max_ring=50):
    # rings through device AND email+address here, so the tiny example links up
    df = add_entities(df)
    df = add_entity_features(df, delay_days=delay)
    return add_ring_features(df, delay_days=delay, max_ring=max_ring,
                             ring_entities=("device", "email_addr"))


def test_shared_device_counts_other_customers():
    out = build(tiny())
    # B's payment: the phone was used by 1 customer (A) before
    assert out.loc[11, "device_uids_before"] == 1
    # A's first payment: nobody used the phone before
    assert out.loc[10, "device_uids_before"] == 0
    # C has no device info -> missing, not 0
    assert np.isnan(out.loc[12, "device_uids_before"])


def test_fraud_label_only_known_after_delay():
    """A's fraud (day 0) becomes known on day 14. B's payment (day 1) on the same
    phone must NOT see it. A's later payment (day 21) must."""
    out = build(tiny(), delay=14)
    assert out.loc[11, "device_fraud_known"] == 0
    assert out.loc[14, "device_fraud_known"] == 1
    assert out.loc[14, "uid_fraud_known"] == 1


def test_ring_grows_and_sees_known_fraud():
    out = build(tiny(), delay=14)
    assert out.loc[10, "ring_uids"] == 1           # A alone (before linking)
    assert out.loc[11, "ring_uids"] == 1           # B before linking to the phone
    assert out.loc[12, "ring_uids"] == 1           # C before linking to x.com|2
    assert out.loc[13, "ring_uids"] == 3           # day 20: A-B-C all connected
    assert out.loc[12, "ring_fraud_known"] == 0    # day 2: A's fraud not known yet
    assert out.loc[13, "ring_fraud_known"] == 1    # day 20: known, C is in A's ring


def test_label_arriving_exactly_now_is_not_used():
    df = pd.DataFrame({"TransactionDT": [0, 14 * DAY], "k": ["x", "x"], "isFraud": [1, 0]})
    n = known_count(df, "k", df["isFraud"], delay_days=14)
    assert list(n) == [0, 0]   # arrives at exactly 14 days -> not yet known
    n = known_count(df, "k", df["isFraud"], delay_days=13.9)
    assert list(n) == [0, 1]


def test_future_does_not_change_past_features():
    """Changing a LATER payment's label must not change any earlier feature."""
    a = build(tiny())
    df = tiny()
    df.loc[13, "isFraud"] = 1
    b = build(df)
    cols = [c for c in a.columns if c.endswith(("_known", "_rate", "_uids_before", "ring_uids", "_per_uid"))]
    pd.testing.assert_frame_equal(a.loc[[10, 11, 12, 13], cols], b.loc[[10, 11, 12, 13], cols])


def test_ring_id_is_not_a_model_feature():
    """ring_id_final uses future links: it must never be in the feature lists."""
    from src.graph import GRAPH_FEATURES
    assert "ring_id_final" not in GRAPH_FEATURES
    out = build(tiny())
    assert out["ring_id_final"].nunique() == 1   # by the end A, B, C are one ring


def test_max_ring_stops_giant_rings():
    """With max_ring=2, A+B may join (2 customers), but C may not join them."""
    out = build(tiny(), max_ring=2)
    assert out.loc[13, "ring_uids"] == 1    # C stays alone
    assert out.loc[14, "ring_uids"] == 2    # A's ring is A+B
