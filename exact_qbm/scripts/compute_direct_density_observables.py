"""Compute direct density-operator observables for a saved exact QBM run."""

from argparse import ArgumentParser
from pathlib import Path
import json
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from exact_qbm.density_observables import qbm_direct_density_operator_observables
from exact_qbm.hamiltonians import make_model


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    config = json.loads((args.run_dir / "run_config.json").read_text(encoding="utf-8"))
    params = np.load(args.run_dir / "params_final.npz")
    theta = params["theta"]
    spec = make_model(config["model"], config["n_visible"], config["n_hidden"])
    observables = qbm_direct_density_operator_observables(
        theta,
        spec.terms,
        spec.dims,
        coupling=config["J"],
        field=config["g"],
    )
    output = args.output or args.run_dir / "direct_density_operator_observables.json"
    output.write_text(json.dumps(observables, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
