"""Generate deterministic synthetic data for smoke tests; not real wine data."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from vinopredict.schema import FEATURES

SAMPLE = {
    "fixed_acidity": 7.4, "volatile_acidity": 0.7, "citric_acid": 0.1,
    "residual_sugar": 1.9, "chlorides": 0.076, "free_sulfur_dioxide": 11.0,
    "total_sulfur_dioxide": 34.0, "density": 0.9978, "ph": 3.51,
    "sulphates": 0.56, "alcohol": 9.4,
}


def make_fixture(path: Path) -> None:
    rng = np.random.default_rng(42)
    rows = []
    for score, n in [(4, 18), (6, 30), (7, 20)]:
        for _ in range(n):
            row = {k: float(v * rng.uniform(0.90, 1.10)) for k, v in SAMPLE.items()}
            row["alcohol"] += 0.3 * (score - 4)
            row["quality"] = score
            rows.append(row)
    # One exact duplicate with a different ID, which must not reach the holdout.
    rows.append(dict(rows[0]))
    frame = pd.DataFrame(rows, columns=[*FEATURES, "quality"])
    frame["Id"] = range(len(frame))
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    make_fixture(parser.parse_args().output)
