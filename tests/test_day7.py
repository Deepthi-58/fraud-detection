import numpy as np
from src.experiments import make_configs, run_key, unique_runs
from src.simulator import choose_reviews


def test_loss_ranking_prefers_big_amounts():
    probs = np.array([0.30, 0.10, 0.05])
    amounts = np.array([10.0, 500.0, 20.0])
    # by probability: payment 0 first; by expected loss (p x amount): payment 1 first
    assert choose_reviews(probs, budget=0.3).tolist() == [True, False, False]
    assert choose_reviews(probs * amounts, budget=0.3).tolist() == [False, True, False]


def test_each_experiment_changes_one_thing():
    configs = make_configs()
    base = configs["policy_feedback"]
    for name, cfg in configs.items():
        changed = [k for k in cfg if cfg[k] != base[k]]
        assert len(changed) <= 1, (name, changed)


def test_shared_settings_run_once():
    configs = make_configs()
    runs = unique_runs(configs)
    # delay14, budget0.01 and policy_feedback are the same setting
    assert len(runs) == len(configs) - 2
    keys = {run_key(cfg, 0) for cfg in runs.values()}
    assert len(keys) == len(runs)
