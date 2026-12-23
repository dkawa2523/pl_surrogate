"""Create the documented CSV+NPZ example with an explicit analytic field."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/foundation_example_temperature"))
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    x, y = np.meshgrid(np.linspace(0, 1, 8), np.linspace(0, 1, 6))
    with (root / "index.csv").open("w", encoding="utf-8", newline="") as stream:
        rows = csv.writer(stream)
        rows.writerow(["case_id", "axis", "power", "fields_npz"])
        for index, power in enumerate((100, 200, 300, 400, 500, 600)):
            filename = f"case_{index:03d}.npz"
            temperature = (280 + 0.1 * power + 5 * x - 2 * y).astype(np.float32)
            np.savez_compressed(root / filename, temperature=temperature)
            rows.writerow([f"case_{index:03d}", 0, power, filename])
    print(root)


if __name__ == "__main__":
    main()
