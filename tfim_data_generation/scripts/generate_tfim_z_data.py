"""Generate a TFIM projective Z-basis dataset."""

from argparse import ArgumentParser
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tfim_data_generation.io import save_dataset
from tfim_data_generation.sampling import generate_dataset


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--N", type=int, required=True)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--g", type=float, default=1.0)
    parser.add_argument("--hz", type=float, default=0.0)
    parser.add_argument("--M", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--solver", choices=["auto", "ed", "dmrg"], default="auto")
    parser.add_argument("--force-ed", action="store_true")
    parser.add_argument("--no-store-psi0", action="store_true")
    parser.add_argument("--output-dir", default="data/tfim_z_measurements")
    args = parser.parse_args()

    result = generate_dataset(
        n_sites=args.N,
        coupling=args.J,
        field=args.g,
        longitudinal_field=args.hz,
        n_samples=args.M,
        seed=args.seed,
        solver=args.solver,
        force_ed=args.force_ed,
        store_psi0=not args.no_store_psi0,
    )
    paths = save_dataset(result, args.output_dir)
    print(paths.npz)
    print(paths.json)


if __name__ == "__main__":
    main()
