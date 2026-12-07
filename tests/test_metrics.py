import numpy as np
from src.metrics import precision_at_rate, recall_at_rate, value_caught_at_rate

# 10 payments, 2 frauds. Scores rank payment 0 highest, then 1, ...
y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0])
scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
amounts = np.array([100, 5, 5, 300, 5, 5, 5, 5, 5, 5])


def test_recall_at_rate():
    assert recall_at_rate(y, scores, 0.1) == 0.5   # top 1 payment: catches 1 of 2 frauds
    assert recall_at_rate(y, scores, 0.4) == 1.0   # top 4 payments: catches both


def test_precision_at_rate():
    assert precision_at_rate(y, scores, 0.2) == 0.5  # top 2: one fraud, one normal


def test_money_caught():
    assert value_caught_at_rate(y, scores, amounts, 0.1) == 0.25  # caught $100 of $400
