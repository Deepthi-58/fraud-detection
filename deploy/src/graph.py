"""Day 9: graph features, to catch fraud RINGS.

The idea
--------
Fraudsters rarely work alone with one card. They reuse the same phone/laptop,
the same email + address, or the same card details across several "customers".
Think of a network (graph):

    customer (uid) ---- device ---- another customer ---- email+address ---- ...

Two customers are CONNECTED if they ever used the same device, the same
email+address, or the same card details. A connected group = a "ring".

Features we build for every payment (all PAST-ONLY):
1. Structure (no labels needed)
   - <entity>_uids_before : how many DIFFERENT customers used this device /
     email+address / card BEFORE this payment ("is this device shared?")
   - ring_uids            : how many customers are in this customer's ring
                            (connected group) just before this payment
2. Label-aware ("guilt by association"), DELAY-AWARE
   - <entity>_fraud_known : how many frauds on this entity were ALREADY KNOWN
   - <entity>_fraud_rate  : the same as a smoothed rate
   - ring_fraud_known / ring_fraud_rate : the same for the whole ring
   A fraud at time t' only becomes known at t' + delay_days (the chargeback).
   Using it earlier would be leakage (the bank couldn't know it yet).

Golden rule (same as Day 2): a payment only sees payments strictly before it,
and only labels that had arrived strictly before it.
"""
import numpy as np
import pandas as pd

from src.features import add_distinct_before

DAY = 86400
PRIOR = 0.035  # roughly the training fraud rate. A fixed constant, so it tells
               # the model nothing about any single payment (no leakage)
BIG = 10**9  # larger than any time (+ delay), keeps keys apart (as in count_in_window)

# extra identity columns that make a device fingerprint sharper (used if present)
DEVICE_EXTRA = ["id_30", "id_31", "id_33"]


def _join(df, cols):
    """Glue several columns into one text key. If the FIRST column is missing,
    the key is missing (no device info -> no device link)."""
    first = df[cols[0]]
    key = first.astype(object).astype(str)
    for c in cols[1:]:
        key = key + "|" + df[c].astype(object).fillna("NA").astype(str)
    return key.where(first.notna())


def add_entities(df):
    """Create the 'link' columns: things two different customers could share."""
    df = df.copy()
    dev_cols = ["DeviceInfo"] + [c for c in DEVICE_EXTRA if c in df.columns]
    df["ent_device"] = _join(df, dev_cols)
    df["ent_email_addr"] = _join(df, ["P_emaildomain", "addr1"])
    # card details WITHOUT the address and start day: same physical card details,
    # possibly used by several "customers"
    df["ent_card"] = _join(df, ["card1", "card2", "card3", "card5", "card4", "card6"])
    return df


ENTITIES = {"device": "ent_device", "email_addr": "ent_email_addr", "card": "ent_card"}


def known_count(df, key, flag, delay_days):
    """For each payment at time t: how many EARLIER payments with the same key
    have flag == 1 AND a label that had arrived before t (t' + delay < t).

    Same searchsorted trick as count_in_window, but the "event time" of an
    earlier payment is when its LABEL arrives, not when it happened.
    Rows with a missing key get NaN.
    """
    keys = df[key]
    valid = keys.notna().to_numpy()
    code = pd.factorize(keys)[0].astype("int64")  # missing -> -1
    t = df["TransactionDT"].to_numpy().astype("int64")
    delay = int(round(delay_days * DAY))

    events = (flag.to_numpy() == 1) & valid
    ev = np.sort(code[events] * BIG + t[events] + delay)  # label arrival per key
    q = code * BIG + t
    # strictly before t: labels arriving exactly at t are NOT yet known
    n = np.searchsorted(ev, q, side="left") - np.searchsorted(ev, code * BIG, side="left")
    out = n.astype("float64")
    out[~valid] = np.nan
    return out


def smoothed_rate(frauds, labelled, prior, strength=20.0):
    """(frauds + prior*strength) / (labelled + strength).

    With no history it equals the overall fraud rate (prior); with lots of
    history it approaches the entity's own fraud rate. Stops "1 fraud out of
    1 payment = 100%" from looking extreme.
    """
    return (frauds + prior * strength) / (labelled + strength)


def add_entity_features(df, delay_days=14, prior=PRIOR):
    """Structure + delay-aware label features for each entity type."""
    df = df.sort_values("TransactionDT", kind="mergesort").copy()
    y = df["isFraud"]
    ones = pd.Series(1, index=df.index)
    for name, col in ENTITIES.items():
        # distinct customers who used this entity before (reuse of Day 4 helper)
        tmp = add_distinct_before(df[["TransactionDT", col, "uid"]].assign(
            **{col: df[col].fillna("__none__")}), col, "uid", name)
        uids = tmp[f"{name}_distinct_before"].astype("float64")
        uids[df[col].isna()] = np.nan
        df[f"{name}_uids_before"] = uids
        fraud_known = known_count(df, col, y, delay_days)
        labelled = known_count(df, col, ones, delay_days)
        df[f"{name}_fraud_known"] = fraud_known
        df[f"{name}_fraud_rate"] = smoothed_rate(fraud_known, labelled, prior)
    # the customer's OWN known fraud history (repeat fraud on the same account)
    fk = known_count(df, "uid", y, delay_days)
    lab = known_count(df, "uid", ones, delay_days)
    df["uid_fraud_known"] = fk
    df["uid_fraud_rate"] = smoothed_rate(fk, lab, prior)
    return df


class _UnionFind:
    """Keeps track of connected groups. Each group remembers how many customers
    it has and how many of its frauds are already known."""

    def __init__(self, n, is_uid):
        self.parent = list(range(n))
        self.n_uids = [int(v) for v in is_uid]
        self.frauds = [0] * n

    def find(self, a):
        p = self.parent
        while p[a] != a:
            p[a] = p[p[a]]  # path halving: keeps trees flat and fast
            a = p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.n_uids[ra] < self.n_uids[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.n_uids[ra] += self.n_uids[rb]
        self.frauds[ra] += self.frauds[rb]


def add_ring_features(df, delay_days=14, max_hub=20, max_ring=50,
                      ring_entities=("device",), prior=PRIOR):
    """Ring = connected group of customers, built up over time.

    We walk through time. Two kinds of events:
      - a payment: FIRST read its ring's size and known frauds (the features),
        THEN connect its customer to its device (and other ring_entities)
      - a label arrival (fraud payment + delay): add 1 known fraud to the ring
        that customer is in at that moment
    At equal times payments come first, so a label arriving exactly at t is
    not used for a payment at t (same rule as known_count).

    Three guards against one meaningless giant ring (Day 9 lesson: without
    them one ring swallowed 34% of all customers on the real data):
      1. ring_entities: link only through SPECIFIC things. A device fingerprint
         (model + OS + browser + screen) is fairly specific; card details and
         email+address are shared by hundreds of normal customers, so they are
         used as entity features but NOT to build rings.
      2. max_hub: once a device has been used by `max_hub` customers, stop
         linking new customers through it (a hub, e.g. a very common phone).
      3. max_ring: never merge two rings if the result would exceed `max_ring`
         customers. Real fraud rings are small; chains of weak links are not.
    """
    df = df.sort_values("TransactionDT", kind="mergesort").copy()
    n = len(df)
    uid_code, uid_vals = pd.factorize(df["uid"])
    offset = len(uid_vals)
    ent_codes = []
    for name in ring_entities:
        codes, vals = pd.factorize(df[ENTITIES[name]])  # missing -> -1
        codes = np.where(codes >= 0, codes + offset, -1)
        ent_codes.append(codes)
        offset += len(vals)
    is_uid = np.zeros(offset, dtype=bool)
    is_uid[: len(uid_vals)] = True
    uf = _UnionFind(offset, is_uid)

    # how many customers each entity already had (structure features above)
    hub_counts = [df[f"{name}_uids_before"].to_numpy() for name in ring_entities]

    t = df["TransactionDT"].to_numpy().astype("int64")
    delay = int(round(delay_days * DAY))
    fraud_rows = np.flatnonzero(df["isFraud"].to_numpy() == 1)
    # events: (time, kind, row) with kind 0 = payment, 1 = label arrival
    ev_time = np.concatenate([t, t[fraud_rows] + delay])
    ev_kind = np.concatenate([np.zeros(n, dtype=np.int8), np.ones(len(fraud_rows), dtype=np.int8)])
    ev_row = np.concatenate([np.arange(n), fraud_rows])
    order = np.lexsort((ev_kind, ev_time))

    ring_uids = np.zeros(n)
    ring_frauds = np.zeros(n)
    uidl = uid_code.tolist()
    ents = [c.tolist() for c in ent_codes]
    hubs = [h.tolist() for h in hub_counts]
    for i in order.tolist():
        row = int(ev_row[i])
        u = uidl[row]
        if ev_kind[i] == 1:
            uf.frauds[uf.find(u)] += 1
            continue
        r = uf.find(u)
        ring_uids[row] = uf.n_uids[r]
        ring_frauds[row] = uf.frauds[r]
        for k in range(len(ents)):
            e = ents[k][row]
            if e < 0 or hubs[k][row] >= max_hub:
                continue
            ru, re_ = uf.find(u), uf.find(e)
            if ru != re_ and uf.n_uids[ru] + uf.n_uids[re_] <= max_ring:
                uf.union(u, e)

    # FOR ANALYSIS ONLY (never a model feature): which ring each customer is in
    # at the END of the data. It uses links from the future, so it would leak.
    roots = np.array([uf.find(u) for u in range(len(uid_vals))])
    df["ring_id_final"] = roots[uid_code]
    df["ring_uids"] = ring_uids
    df["ring_fraud_known"] = ring_frauds
    # known frauds per customer in the ring, smoothed like smoothed_rate
    df["ring_fraud_per_uid"] = (ring_frauds + prior * 5) / (ring_uids + 5)
    return df


def build_graph_features(df, delay_days=14, max_hub=20, max_ring=50, ring_entities=("device",)):
    """All Day 9 features. `df` must already have Day 4's `uid` column."""
    df = add_entities(df)
    df = add_entity_features(df, delay_days=delay_days)
    df = add_ring_features(df, delay_days=delay_days, max_hub=max_hub,
                           max_ring=max_ring, ring_entities=ring_entities)
    return df


GRAPH_STRUCTURE = ["device_uids_before", "email_addr_uids_before", "card_uids_before", "ring_uids"]
GRAPH_LABELS = [
    "device_fraud_known", "device_fraud_rate",
    "email_addr_fraud_known", "email_addr_fraud_rate",
    "card_fraud_known", "card_fraud_rate",
    "uid_fraud_known", "uid_fraud_rate",
    "ring_fraud_known", "ring_fraud_per_uid",
]
GRAPH_FEATURES = GRAPH_STRUCTURE + GRAPH_LABELS
# the customer's OWN fraud history is not really a "graph" feature: model E
# leaves it out to show how much the NETWORK adds on its own
NETWORK_ONLY = [c for c in GRAPH_FEATURES if not c.startswith("uid_")]


# plain-English templates for SHAP reasons (adds to explain.READABLE)
GRAPH_READABLE = {
    "device_uids_before": "device used by {v:.0f} other customers before",
    "email_addr_uids_before": "email+address used by {v:.0f} other customers before",
    "card_uids_before": "card details used by {v:.0f} other customers before",
    "ring_uids": "customer belongs to a ring of {v:.0f} linked customers",
    "device_fraud_known": "{v:.0f} known frauds on this device",
    "device_fraud_rate": "device's known fraud rate {v:.1%}",
    "email_addr_fraud_known": "{v:.0f} known frauds on this email+address",
    "email_addr_fraud_rate": "email+address known fraud rate {v:.1%}",
    "card_fraud_known": "{v:.0f} known frauds on these card details",
    "card_fraud_rate": "card details' known fraud rate {v:.1%}",
    "uid_fraud_known": "customer already has {v:.0f} known frauds",
    "uid_fraud_rate": "customer's known fraud rate {v:.1%}",
    "ring_fraud_known": "{v:.0f} known frauds in this customer's ring",
    "ring_fraud_per_uid": "ring's known frauds per customer {v:.2f}",
}
