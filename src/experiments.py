"""Run many simulator settings, save every run to disk, and summarise.

Every run is saved as its own small file in results/sim_runs/. If a file
already exists the run is SKIPPED, so you can stop the notebook at any time
and continue later without losing finished runs.
"""
import os
import time

import numpy as np
import pandas as pd

from src.simulator import run_simulation

BASE = {"delay": 14, "budget": 0.01, "policy": "feedback", "explore": 0.15, "rank_by": "prob"}


def make_configs():
    """The experiment grid. Each experiment changes ONE thing from BASE."""
    configs = {}
    for d in [0, 7, 14, 21]:                                   # 1) how late do labels arrive?
        configs[f"delay{d}"] = dict(BASE, delay=d)
    for k in [0.005, 0.01, 0.02]:                              # 2) how many reviews per day?
        configs[f"budget{k}"] = dict(BASE, budget=k)
    for p in ["never", "delayed", "feedback", "explore"]:      # 3) which retraining policy?
        configs[f"policy_{p}"] = dict(BASE, policy=p)
    configs["rank_loss"] = dict(BASE, rank_by="loss")          # 4) order the queue by p x amount
    return configs


def unique_runs(configs):
    """Several experiments share the BASE setting (e.g. delay14 = budget0.01 =
    policy_feedback). Run each distinct setting only once."""
    seen = {}
    for name, cfg in configs.items():
        key = tuple(sorted(cfg.items()))
        seen.setdefault(key, (name, cfg))
    return {name: cfg for name, cfg in seen.values()}


def run_key(cfg, seed):
    return (f"D{cfg['delay']}_K{cfg['budget']}_{cfg['policy']}_E{cfg['explore']}"
            f"_{cfg['rank_by']}_s{seed}")


def run_grid(feats, configs, seeds=(0, 1, 2), out_dir="../results/sim_runs"):
    os.makedirs(out_dir, exist_ok=True)
    todo = [(cfg, s) for cfg in unique_runs(configs).values() for s in seeds]
    for i, (cfg, seed) in enumerate(todo, 1):
        path = os.path.join(out_dir, run_key(cfg, seed) + ".parquet")
        if os.path.exists(path):
            print(f"[{i}/{len(todo)}] skip (already done): {run_key(cfg, seed)}")
            continue
        t = time.time()
        log, _ = run_simulation(feats, seed=seed, verbose=False, **cfg)
        log.to_parquet(path)
        print(f"[{i}/{len(todo)}] done in {time.time() - t:.0f} s: {run_key(cfg, seed)}")


def load_runs(configs, seeds=(0, 1, 2), out_dir="../results/sim_runs"):
    """One row per (experiment, seed) with the totals over the whole replay."""
    rows = []
    for name, cfg in configs.items():
        for seed in seeds:
            path = os.path.join(out_dir, run_key(cfg, seed) + ".parquet")
            if not os.path.exists(path):
                continue
            log = pd.read_parquet(path)
            rows.append({
                "experiment": name, "seed": seed, **cfg,
                "fraud_caught_%": 100 * log["fraud_caught"].sum() / log["frauds"].sum(),
                "fraud_$_caught_%": 100 * log["fraud_$_caught"].sum() / log["fraud_$"].sum(),
                "mean_daily_pr_auc": log["pr_auc"].mean(),
                "late_fraud_caught_%": _late(log),
            })
    return pd.DataFrame(rows)


def _late(log):
    """Fraud caught in the second half of the replay, where drift matters most."""
    half = log.index.min() + (log.index.max() - log.index.min()) // 2
    late = log[log.index > half]
    return 100 * late["fraud_caught"].sum() / late["frauds"].sum()


def summarise(runs, names):
    """Mean and spread (standard deviation) across seeds for the chosen experiments."""
    part = runs[runs["experiment"].isin(names)]
    metrics = ["fraud_caught_%", "fraud_$_caught_%", "late_fraud_caught_%", "mean_daily_pr_auc"]
    out = part.groupby("experiment")[metrics].agg(["mean", "std"]).round(2)
    return out.loc[[n for n in names if n in out.index]]


def weekly_curve(cfg, seeds=(0, 1, 2), out_dir="../results/sim_runs", metric="recall"):
    """Average weekly recall@budget across seeds, for plotting over time."""
    curves = []
    for seed in seeds:
        path = os.path.join(out_dir, run_key(cfg, seed) + ".parquet")
        if os.path.exists(path):
            log = pd.read_parquet(path)
            week = (log.index - log.index.min()) // 7
            w = log.groupby(week)[["fraud_caught", "frauds"]].sum()
            curves.append(w["fraud_caught"] / w["frauds"])
    # one value per week of the replay, averaged over the seeds
    if not curves:
        return pd.Series(dtype=float)
    out = pd.concat(curves, axis=1).mean(axis=1)
    out.index.name = "week"
    return out
