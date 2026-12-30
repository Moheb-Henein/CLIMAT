"""Print the paper's metrics for finished runs, per run and as mean ± standard deviation over seeds.

    python summarize_results.py                 # every variant in logs/<dataset>/paper
    python summarize_results.py --only full     # selected variants

The run with seed 2026 is the one in the main tables. It is shown, but left out of the means, which
the ablation tables take over seeds 42, 123 and 605.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from run_paper_experiments import MAIN_SEED

CLASSES = {
    "transient": ["Sunny", "Cloudy", "Foggy", "Snowy", "Moist", "Rainy", "Other"],
    "MLW": ["Sunny", "Cloudy", "Foggy", "Rainy", "Snowy"],
}
AGGREGATES = ["CP", "CR", "CF1", "OP", "OR", "OF1"]


def metrics(target, probability, dataset, threshold=0.5):
    truth, predicted = target >= threshold, probability >= threshold
    if dataset == "transient":  # "other" means that none of the six labels applies
        truth = np.column_stack([truth, ~truth.any(1)])
        predicted = np.column_stack([predicted, ~predicted.any(1)])
    hits, guesses, positives = (truth & predicted).sum(0), predicted.sum(0), truth.sum(0)
    precision, recall = hits / np.maximum(guesses, 1), hits / np.maximum(positives, 1)
    f1 = 2 * hits / np.maximum(guesses + positives, 1)
    cp, cr = precision.mean(), recall.mean()
    op, or_ = hits.sum() / guesses.sum(), hits.sum() / positives.sum()
    row = dict(zip(AGGREGATES, (cp, cr, 2 * cp * cr / (cp + cr), op, or_, 2 * op * or_ / (op + or_))))
    for name, values in (("P", precision), ("R", recall), ("F1", f1)):
        row.update({f"{label} {name}": value for label, value in zip(CLASSES[dataset], values)})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="paper")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--digits", type=int, default=4, help="Decimals in the mean and deviation tables")
    options = parser.parse_args()
    for dataset, classes in CLASSES.items():
        groups = defaultdict(list)
        for path in sorted(glob.glob(os.path.join("logs", dataset, options.name, "*", "results.json"))):
            variant, seed = os.path.basename(os.path.dirname(path)).rsplit("_seed", 1)
            if options.only and variant not in options.only:
                continue
            result = json.load(open(path))
            saved = np.load(os.path.join(os.path.dirname(path), "test_predictions.npz"))
            row = metrics(saved["target"], saved["probability"], dataset)
            assert abs(row["CF1"] - result["CF1"]) < 1e-9 and abs(row["OF1"] - result["OF1"]) < 1e-9, path
            row["mAP"] = result["mAP"]
            if int(seed) != MAIN_SEED:
                groups[variant].append(row)
            print(f"\n{dataset} {variant}, seed {seed}: best epoch {result['best_epoch']} of {result['epochs_run']}, "
                  f"validation CF1 {result['valid_cf1']:.4f}, mAP {result['mAP']:.4f}")
            print("  " + "  ".join(f"{key} {row[key]:.4f}" for key in AGGREGATES))
            for name in ("P", "R", "F1"):
                print(f"  {name:2s} " + "  ".join(f"{label} {row[f'{label} {name}']:.3f}" for label in classes))
        for variant, rows in groups.items():
            if len(rows) > 1:
                print(f"\n{dataset} {variant}: mean ± sample standard deviation over {len(rows)} seeds")
                show = lambda key: (
                    f"{np.mean([r[key] for r in rows]):.{options.digits}f} ± {np.std([r[key] for r in rows], ddof=1):.{options.digits}f}")
                print("  " + "  ".join(f"{key} {show(key)}" for key in AGGREGATES + ["mAP"]))
                for label in classes:
                    print(f"  {label:7s}" + "  ".join(f"{name} {show(f'{label} {name}')}" for name in ("P", "R", "F1")))


if __name__ == "__main__":
    main()
