"""Plot accuracy checks for generated TFIM Z-basis datasets."""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np


DATA_DIR = Path("data/tfim_z_measurements")
OUTPUT = Path("artifacts/tfim_z_generation_accuracy.png")
FIELDS = [0.5, 1.0, 2.0]
N_SITES = 8
COUPLING = 1.0
N_SAMPLES = 10_000
SEED = 0


def dataset_json(field: float) -> Path:
    stem = (
        f"tfim_obc_N{N_SITES:03d}_J{COUPLING:.3f}_g{field:.3f}_"
        f"M{N_SAMPLES:06d}_seed{SEED:03d}_ed"
    )
    return DATA_DIR / f"{stem}.json"


def load_rows() -> list[dict]:
    rows = []
    for field in FIELDS:
        metadata = json.loads(dataset_json(field).read_text(encoding="utf-8"))
        exact = metadata["observables_exact"]
        empirical = metadata["observables_empirical"]
        mean_z_exact = np.asarray(exact["mean_z"])
        mean_z_emp = np.asarray(empirical["mean_z"])
        zz_exact = np.asarray(exact["zz_nearest"])
        zz_emp = np.asarray(empirical["zz_nearest"])
        rows.append(
            {
                "field": field,
                "mean_z_exact": mean_z_exact,
                "mean_z_emp": mean_z_emp,
                "zz_exact": zz_exact,
                "zz_emp": zz_emp,
                "energy_ed": metadata["energy_exact_diagonalization"],
                "energy_jw": metadata["energy_jordan_wigner"],
                "energy_dmrg": metadata["energy_dmrg"],
            }
        )
    return rows


def main() -> None:
    rows = load_rows()
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    colors = plt.cm.Set2(np.linspace(0.05, 0.85, len(rows)))
    sites = np.arange(1, N_SITES + 1)
    bonds = np.arange(1, N_SITES)

    for row, color in zip(rows, colors, strict=True):
        label = f"g={row['field']:.1f}"
        axes[0, 0].plot(sites, row["mean_z_exact"], "-", color=color, label=f"{label} exact")
        axes[0, 0].plot(sites, row["mean_z_emp"], "o", color=color, markersize=4, label=f"{label} samples")
        axes[0, 1].plot(bonds, row["zz_exact"], "-", color=color, label=f"{label} exact")
        axes[0, 1].plot(bonds, row["zz_emp"], "s", color=color, markersize=4, label=f"{label} samples")

    fields = np.asarray([row["field"] for row in rows])
    ed_energy = np.asarray([row["energy_ed"] for row in rows])
    jw_energy = np.asarray([row["energy_jw"] for row in rows])
    dmrg_energy = np.asarray([row["energy_dmrg"] for row in rows])
    axes[1, 0].plot(fields, ed_energy, "o-", label="ED")
    axes[1, 0].plot(fields, jw_energy, "x--", label="JW")
    axes[1, 0].plot(fields, dmrg_energy, "+:", label="DMRG")

    mean_z_error = [np.max(np.abs(row["mean_z_emp"] - row["mean_z_exact"])) for row in rows]
    zz_error = [np.max(np.abs(row["zz_emp"] - row["zz_exact"])) for row in rows]
    axes[1, 1].plot(fields, mean_z_error, "o-", label="max |<Z> sample - exact|")
    axes[1, 1].plot(fields, zz_error, "s-", label="max |<ZZ> sample - exact|")

    axes[0, 0].set_title("One-site Z observables")
    axes[0, 0].set_xlabel("site i")
    axes[0, 0].set_ylabel("<Z_i>")
    axes[0, 1].set_title("Nearest-neighbor Z correlations")
    axes[0, 1].set_xlabel("bond i,i+1")
    axes[0, 1].set_ylabel("<Z_i Z_{i+1}>")
    axes[1, 0].set_title("Energy sanity check")
    axes[1, 0].set_xlabel("g, with J=1")
    axes[1, 0].set_ylabel("ground-state energy")
    axes[1, 1].set_title("Sampling error summary")
    axes[1, 1].set_xlabel("g, with J=1")
    axes[1, 1].set_ylabel("max absolute error")

    for ax in axes.flat:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)

    fig.suptitle(f"TFIM Z-basis data-generation checks, N={N_SITES}, M={N_SAMPLES}, seed={SEED}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180)
    print(OUTPUT)
    for row in rows:
        print(
            f"g={row['field']:.1f}: "
            f"max |d<Z>|={np.max(np.abs(row['mean_z_emp'] - row['mean_z_exact'])):.4f}, "
            f"max |d<ZZ>|={np.max(np.abs(row['zz_emp'] - row['zz_exact'])):.4f}, "
            f"max energy solver spread={np.ptp([row['energy_ed'], row['energy_jw'], row['energy_dmrg']]):.2e}"
        )


if __name__ == "__main__":
    main()
