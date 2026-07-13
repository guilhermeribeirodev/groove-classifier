"""
Computes per-feature mean/std from the training dataset and saves them
as the baseline for production drift monitoring. Run this once after
generating the training dataset — the API's drift monitor loads this
file at startup.
"""

import json
import numpy as np
from features import extract_features


def main(dataset_path: str = "dataset.json", output_path: str = "baseline_stats.json"):
    with open(dataset_path) as f:
        data = json.load(f)

    X = np.array([extract_features(d["pattern"]) for d in data])

    stats = {
        "mean": X.mean(axis=0).tolist(),
        "std": X.std(axis=0).tolist(),
        "n_samples": len(X),
    }

    with open(output_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Baseline stats computed from {len(X)} samples, saved to {output_path}")


if __name__ == "__main__":
    main()
