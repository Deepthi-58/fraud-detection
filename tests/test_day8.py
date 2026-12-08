import numpy as np
from src.experiments import make_configs, make_configs_day8, run_key
from src.simulator import believed_labels, hybrid_queue, psi


def test_psi_same_vs_shifted():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 5000)) < 0.02          # same distribution -> ~0
    assert psi(a, rng.normal(1.0, 1, 5000)) > 0.25        # shifted by 1 std -> big shift


def test_unreported_fraud_looks_good():
    y        = np.array([1, 1, 1, 0])
    reviewed = np.array([True, False, False, False])
    reported = np.array([False, True, False, False])
    # reviewed fraud: found | reported fraud: found | unreported fraud: looks good (0)
    assert believed_labels(y, reviewed, reported).tolist() == [1, 1, 0, 0]
    # without analyst feedback, the reviewed-but-unreported fraud is also lost
    assert believed_labels(y, reviewed, reported, use_feedback=False).tolist() == [0, 1, 0, 0]


def test_hybrid_queue_splits_budget():
    scores  = np.array([0.9, 0.8, 0.2, 0.1, 0.05, 0.01, 0.01, 0.01, 0.01, 0.01])
    amounts = np.array([10,  10,  2000, 5000, 10, 10, 10, 10, 10, 10], dtype=float)
    r = hybrid_queue(scores, amounts, budget=0.4, share_prob=0.5)   # 4 reviews: 2 + 2
    assert r.tolist()[:4] == [True, True, True, True]                # 2 by probability, 2 by loss
    assert r.sum() == 4


def test_day7_runs_keep_their_names():
    # Day 8 added settings must not rename Day 7's saved runs
    for cfg in make_configs().values():
        name = run_key(cfg, 0)
        assert "_R" not in name and "_T" not in name and "_H" not in name
    assert run_key(make_configs_day8()["report0.5_feedback"], 0).endswith("_R0.5_s0")


def test_categorical_psi():
    import pandas as pd
    from src.monitoring import categorical_psi
    a = pd.Series(["W"] * 70 + ["C"] * 30)
    assert categorical_psi(a, pd.Series(["W"] * 70 + ["C"] * 30)) < 1e-9   # same mix -> 0
    assert categorical_psi(a, pd.Series(["W"] * 30 + ["C"] * 70)) > 0.25   # flipped mix -> big
