"""Day 13: the 5 figures for the README, saved to docs/figures/.

Run from the project folder:   python scripts/make_readme_figures.py
The numbers below are copied from my results (results/*.csv and the notes of Days 6-10),
so the figures can be rebuilt without the Kaggle data. Each figure's title states the finding.
"""
import os

import matplotlib
matplotlib.use("Agg")                      # draw to files, no window
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figures")

ACCENT, NEUTRAL, INK, MUTED, GRID = "#3157d5", "#b8c0cc", "#1f2937", "#6b7280", "#e5e7eb"

# ---- my results ---------------------------------------------------------------------------
GRAPH_MODELS = [  # Day 9, test period (days 141-182), PR-AUC
    ("A  Day 5 features", 0.484), ("B  + graph structure", 0.474),
    ("E  C without the customer's own history", 0.631), ("C  + known-fraud links (14-day delay)", 0.643),
]
GRAPH_OPTIMISTIC = ("D  same as C, instant labels (not realistic)", 0.848)
RING_RATES = [("0", 2.8), ("1", 22.4), ("2-4", 29.1), ("5+", 29.4)]   # Day 9: fraud rate by known frauds in ring
TEST_FRAUD_RATE = 3.4
POLICIES = [("Best F1 threshold", 31.3), ("Best cost threshold", 43.0), ("Expected-cost rule\n(amount-aware)", 55.0)]
SIMULATOR = {"Fraud caught": (23.12, 25.67), "Fraud $ caught": (16.02, 21.16)}   # Day 10, 1% budget, 14-day delay
FEEDBACK_GAP = [("100%", 0.09), ("50%", 0.37), ("25%", 0.79)]   # Day 8: P3 minus P2, points of fraud caught


def _style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=13, color=INK, fontweight="bold", pad=12)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=10)
    ax.set_axisbelow(True)


def _save(fig, out, name):
    fig.tight_layout()
    path = os.path.join(out, name)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return name


def fig_graph_models(out):
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    names = [n for n, _ in GRAPH_MODELS] + [GRAPH_OPTIMISTIC[0]]
    vals = [v for _, v in GRAPH_MODELS] + [GRAPH_OPTIMISTIC[1]]
    colors = [NEUTRAL, NEUTRAL, NEUTRAL, ACCENT]
    bars = ax.barh(names[:4], vals[:4], color=colors, height=0.55, edgecolor="white", linewidth=2)
    ax.barh(names[4], vals[4], height=0.55, color="white", edgecolor=NEUTRAL, hatch="///", linewidth=1)
    for y, v in enumerate(vals):
        ax.text(v + 0.01, y, f"{v:.3f}", va="center", color=INK, fontsize=10)
    ax.set_xlim(0, 1.0)
    ax.xaxis.grid(True, color=GRID)
    ax.invert_yaxis()
    _style(ax, "Known-fraud links lift test PR-AUC from 0.48 to 0.64", xlabel="PR-AUC on test days 141-182 (random = 0.034)")
    return _save(fig, out, "1_graph_features.png")


def fig_rings(out):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    labels, vals = zip(*RING_RATES)
    ax.bar(labels, vals, color=ACCENT, width=0.55, edgecolor="white", linewidth=2)
    for x, v in enumerate(vals):
        ax.text(x, v + 0.8, f"{v:.1f}%", ha="center", color=INK, fontsize=10)
    ax.axhline(TEST_FRAUD_RATE, color=MUTED, linestyle="--", linewidth=1, label=f"average fraud rate {TEST_FRAUD_RATE}%")
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=MUTED)
    ax.set_ylim(0, 35)
    ax.yaxis.grid(True, color=GRID)
    _style(ax, "A payment's fraud rate jumps ~8x once its\ndevice ring has a known fraud",
           xlabel="Known frauds in the payment's device ring (at payment time)", ylabel="Fraud rate (%)")
    return _save(fig, out, "2_fraud_rings.png")


def fig_policies(out):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    labels, vals = zip(*POLICIES)
    ax.bar(labels, vals, color=[NEUTRAL, NEUTRAL, ACCENT], width=0.5, edgecolor="white", linewidth=2)
    for x, v in enumerate(vals):
        ax.text(x, v + 1.2, f"{v:.0f}%", ha="center", color=INK, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 65)
    ax.yaxis.grid(True, color=GRID)
    _style(ax, "Deciding by money saves 55% of fraud costs", ylabel="Fraud-related cost saved vs no model (%)")
    return _save(fig, out, "3_decision_policies.png")


def fig_simulator(out):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    groups = list(SIMULATOR)
    w = 0.32
    for i, (label, color) in enumerate([("Without graph features", NEUTRAL), ("With graph features", ACCENT)]):
        xs = [g + (i - 0.5) * (w + 0.03) for g in range(len(groups))]
        vals = [SIMULATOR[g][i] for g in groups]
        ax.bar(xs, vals, width=w, color=color, label=label, edgecolor="white", linewidth=2)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.5, f"{v:.1f}%", ha="center", color=INK, fontsize=10)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, 32)
    ax.yaxis.grid(True, color=GRID)
    ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK)
    _style(ax, "6-month replay: graph features catch more fraud\n(1% review budget, 14-day label delay)",
           ylabel="Share of all fraud (%)")
    return _save(fig, out, "4_simulator.png")


def fig_feedback(out):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    labels, vals = zip(*FEEDBACK_GAP)
    ax.bar(labels, vals, color=ACCENT, width=0.5, edgecolor="white", linewidth=2)
    for x, v in enumerate(vals):
        ax.text(x, v + 0.02, f"+{v:.2f}", ha="center", color=INK, fontsize=10)
    ax.set_ylim(0, 0.95)
    ax.yaxis.grid(True, color=GRID)
    _style(ax, "Analyst feedback matters most when\nmissed fraud goes unreported",
           xlabel="Share of missed fraud that becomes a chargeback",
           ylabel="Extra fraud caught with\nanalyst feedback (points)")
    return _save(fig, out, "5_feedback_value.png")


def make_all(out=OUT):
    os.makedirs(out, exist_ok=True)
    return [f(out) for f in (fig_graph_models, fig_rings, fig_policies, fig_simulator, fig_feedback)]


if __name__ == "__main__":
    for name in make_all():
        print("saved docs/figures/" + name)
