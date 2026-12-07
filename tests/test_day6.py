import numpy as np
from src.decision import expected_cost_rule, outcome_costs
from src.simulator import choose_reviews, label_known_days, training_mask

# ---------------- decision
def test_outcome_costs_by_hand():
    y = np.array([1, 1, 0, 0])
    flagged = np.array([True, False, True, False])
    amounts = np.array([100.0, 200.0, 50.0, 50.0])
    costs = {"review": 5.0, "friction": 10.0, "chargeback": 15.0}
    r = outcome_costs(y, flagged, amounts, costs)
    # 2 reviews x $5 + 1 false alarm x $10 + missed fraud ($200 + $15) = 235
    assert r["total_cost_$"] == 235.0
    assert r["caught"] == 1 and r["missed"] == 1 and r["false_alarms"] == 1


def test_expected_cost_rule_prefers_big_payments():
    costs = {"review": 5.0, "friction": 10.0, "chargeback": 15.0}
    p = np.array([0.05, 0.05])
    amounts = np.array([20.0, 1000.0])
    # same probability: the $1000 payment is worth reviewing, the $20 one is not
    assert expected_cost_rule(p, amounts, costs).tolist() == [False, True]

# ---------------- simulator
def test_choose_reviews_budget_and_top():
    scores = np.arange(200) / 200.0          # payment 199 has the highest score
    r = choose_reviews(scores, budget=0.05)  # 5% of 200 = 10 reviews
    assert r.sum() == 10
    assert r[190:].all()                     # exactly the 10 highest scores


def test_choose_reviews_exploration():
    scores = np.arange(200) / 200.0
    r = choose_reviews(scores, budget=0.05, explore=0.3, rng=np.random.default_rng(1))
    assert r.sum() == 10
    assert r[193:].all()                     # 7 from the top (70%)
    assert r[:190].sum() == 3                # 3 random ones outside the top 10


def test_label_known_days():
    days = np.array([10, 10, 10])
    reviewed = np.array([True, False, False])
    assert label_known_days(days, reviewed, delay=14).tolist() == [10, 24, 24]


def test_no_label_used_before_it_exists():
    known = np.array([5, 9, 10, 24, np.inf])
    # at the start of day 10, only labels known on days 5 and 9 may be used
    assert training_mask(known, current_day=10).tolist() == [True, True, False, False, False]
