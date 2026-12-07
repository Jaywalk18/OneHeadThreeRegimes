"""Recompute the equal-cell analysis of the core grid and the standard-view replications."""
import argparse
import csv
import json
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
from scipy.stats import t


HERE = Path(__file__).resolve().parent
OBJECTIVES = ("simclr", "moco", "byol", "simsiam", "vicreg", "barlow")
HEADS = ("mlp", "eml", "signed_power", "tanh", "beml")


def load_core(path):
    final = np.full((len(OBJECTIVES), len(HEADS), 3), np.nan)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            i = OBJECTIVES.index(row["objective"])
            j = HEADS.index(row["head"])
            seed = int(row["seed"])
            if seed not in (0, 1, 2) or np.isfinite(final[i, j, seed]):
                raise ValueError(f"Unexpected or duplicate core seed: {i}, {j}, {seed}")
            value = float(row["final_top1_pct"])
            if not 0 <= value <= 100:
                raise ValueError("Accuracy must be a finite percentage")
            final[i, j, seed] = value
    if not np.isfinite(final).all():
        raise ValueError("The core grid requires all three observations in every cell")
    return final


def table_means(final):
    """Cell means rounded half-up to two decimals."""
    return np.asarray([[float((sum(Decimal(str(v)) for v in cell) / len(cell))
                              .quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
                        for cell in row] for row in final])


def variance_shares(means):
    grand = means.mean(axis=(-2, -1), keepdims=True)
    row = means.mean(axis=-1, keepdims=True) - grand
    col = means.mean(axis=-2, keepdims=True) - grand
    residual = means - grand - row - col
    parts = np.stack([np.mean(term**2, axis=(-2, -1))
                      for term in (row, col, residual)], axis=-1)
    total = parts.sum(axis=-1, keepdims=True)
    if (total == 0).any():
        raise ValueError("Variance shares are undefined for a constant grid")
    return parts / total


def interaction_interval(values, repetitions, seed):
    """Resample the observed seeds independently within each objective/head cell."""
    rng = np.random.default_rng(seed)
    interactions = []
    for start in range(0, repetitions, 1000):
        size = min(1000, repetitions - start)
        indices = rng.integers(values.shape[-1], size=(size,) + values.shape)
        samples = np.take_along_axis(values[None, ...], indices, axis=-1)
        interactions.extend(variance_shares(samples.mean(axis=-1))[..., 2])
    return (100 * np.quantile(interactions, [0.025, 0.975])).tolist()


def welch_contrast(groups):
    """(Barlow Tanh - MLP) - (VICReg Tanh - MLP), four independent cells."""
    keys = (("barlow", "tanh"), ("barlow", "mlp"), ("vicreg", "tanh"), ("vicreg", "mlp"))
    cells = [np.asarray(groups[key], dtype=float) for key in keys]
    estimate = sum(sign * cell.mean() for sign, cell in zip((1, -1, -1, 1), cells))
    terms = [cell.var(ddof=1) / cell.size for cell in cells]
    variance = sum(terms)
    if variance == 0:
        return {"estimate_pp": float(estimate), "ci95_pp": None, "df": None}
    df = variance**2 / sum(term**2 / (cell.size - 1) for term, cell in zip(terms, cells))
    half = t.ppf(0.975, df) * np.sqrt(variance)
    return {"estimate_pp": float(estimate), "ci95_pp": [float(estimate-half), float(estimate+half)],
            "df": float(df)}


def load_standard(path):
    groups = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["campaign"], row["backbone"], row["objective"], row["head"], float(row["train_lr"]))
            seed = int(row["seed"])
            acc = float(row["test_acc_fraction"])
            if row["augmentation"] != "standard" or not 0 <= acc <= 1 or seed in groups[key]:
                raise ValueError(f"Invalid standard-view observation: {key}, seed {seed}")
            groups[key][seed] = 100 * acc
    for key, runs in groups.items():
        if len(runs) != 3:
            raise ValueError(f"Expected three seeds for {key}")
    return groups


def summarize(core, standard, repetitions, seed):
    if repetitions < 1:
        raise ValueError("At least one bootstrap replicate is required")
    final = load_core(core)
    means = table_means(final)
    groups = load_standard(standard)
    standard_stats = []
    for (campaign, backbone, objective, head, lr), runs in groups.items():
        a = list(runs.values())
        standard_stats.append(dict(campaign=campaign, backbone=backbone, objective=objective,
                                   head=head, lr=lr, seeds=sorted(runs), mean_pct=float(np.mean(a)),
                                   population_sd_pp=float(np.std(a))))
    contrasts = {"core_resnet18": welch_contrast({
        (obj, head): final[i, j] for i, obj in enumerate(OBJECTIVES) for j, head in enumerate(HEADS)
    })}
    for backbone in ("resnet18", "resnet50"):
        campaign = "standard_covariance" if backbone == "resnet18" else "r50_standard"
        selected = {(obj, head): list(runs.values()) for (exp, arch, obj, head, lr), runs
                    in groups.items() if exp == campaign and arch == backbone}
        contrasts["standard_" + backbone] = welch_contrast(selected)
    shares = 100 * variance_shares(final.mean(axis=-1))
    return {
        "objectives": OBJECTIVES, "heads": HEADS, "core_cell_means_pct": means.tolist(),
        "core_ranges_pp": np.ptp(means, axis=1).round(2).tolist(),
        "core_population_sd_pp": final.std(axis=-1).tolist(),
        "equal_cell_variance_share_pct": dict(zip(("objective", "head", "interaction"), shares.tolist())),
        "interaction_percentile95_pct": interaction_interval(final, repetitions, seed),
        "bootstrap_replicates": repetitions, "bootstrap_seed": seed,
        "barlow_minus_vicreg_tanh_contrast": contrasts, "standard_cells": standard_stats,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, default=HERE / "core_runs.csv")
    parser.add_argument("--standard", type=Path, default=HERE / "standard_runs.csv")
    parser.add_argument("--replicates", type=int, default=100_000)
    parser.add_argument("--bootstrap-seed", type=int, default=215020260930)
    args = parser.parse_args()
    print(json.dumps(summarize(args.core, args.standard, args.replicates, args.bootstrap_seed),
                     indent=2, allow_nan=False))
