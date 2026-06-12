"""Validate a generated TFIM projective Z-basis dataset."""

from argparse import ArgumentParser
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tfim_data_generation.validation import validate_dataset


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("npz_path")
    parser.add_argument("json_path")
    args = parser.parse_args()

    checks = validate_dataset(args.npz_path, args.json_path)
    for name, passed in checks.items():
        print(f"{name}: {passed}")
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
