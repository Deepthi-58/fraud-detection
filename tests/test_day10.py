"""Day 10 tests: graph features inside the simulator only see labels the team RECEIVED."""
import numpy as np
import pandas as pd

from src.experiments import make_configs, make_configs_day8, make_configs_day10, run_key
from src.simulator import GraphLabelState


def tiny():
    # 4 payments: rows 0-2 on the same card, row 3 on another card; row 3 has no device
    return pd.DataFrame({
        "ent_device":     ["d1", "d1", "d1", None],
        "ent_email_addr": ["e1", "e1", "e1", "e2"],
        "ent_card":       ["c1", "c1", "c1", "c2"],
        "uid":            ["u1", "u1", "u2", "u3"],
    })


def test_label_usable_only_from_the_day_after_it_arrives():
    s = GraphLabelState(tiny())
    s.post(np.array([0]), arrival_day=np.array([5]), labels=np.array([1]))
    s.open_mail(5)                       # start of day 5: the label arrives DURING day 5
    assert s.features(np.array([1]))["card_fraud_known"][0] == 0
    s.open_mail(6)                       # start of day 6: now it's known
    assert s.features(np.array([1]))["card_fraud_known"][0] == 1
    assert s.features(np.array([1]))["uid_fraud_known"][0] == 1   # same customer u1
    assert s.features(np.array([2]))["uid_fraud_known"][0] == 0   # other customer u2


def test_unreported_fraud_counts_as_good():
    """A fraud nobody reported arrives as label 0: it adds to 'labelled' but not to
    'fraud_known', so the rate goes DOWN, exactly like the team's belief."""
    s = GraphLabelState(tiny())
    s.post(np.array([0, 1]), arrival_day=np.array([3, 3]), labels=np.array([0, 0]))
    s.open_mail(4)
    f = s.features(np.array([2]))
    assert f["card_fraud_known"][0] == 0
    assert f["card_fraud_rate"][0] < 0.035            # 2 "good" labels pull it below the prior


def test_missing_key_gives_missing_feature():
    s = GraphLabelState(tiny())
    f = s.features(np.array([3]))
    assert np.isnan(f["device_fraud_known"][0]) and np.isnan(f["device_fraud_rate"][0])
    assert f["card_fraud_known"][0] == 0               # card is known, just no fraud yet


def test_old_runs_keep_their_names_and_graph_runs_get_G():
    old = {run_key(c, 0) for c in list(make_configs().values()) + list(make_configs_day8().values())}
    c10 = make_configs_day10()
    for name, cfg in c10.items():
        if name.startswith("nograph_"):
            assert run_key(cfg, 0) in old            # reused from Day 7/8, not re-run
        else:
            assert run_key(cfg, 0).endswith("_G_s0")
