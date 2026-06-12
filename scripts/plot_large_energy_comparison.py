"""Plot larger-chain TFIM ground-state energies from JW and DMRG."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tfim_reference import TFIMParameters, jw_ground_energy, solve_dmrg


FIELDS = np.array([0.5, 1.0, 2.0])
SYSTEM_SIZES = [12, 16, 20]
OUTPUT = Path("artifacts/large_energy_comparison.png")


def main() -> None:
    fig, (energy_ax, error_ax) = plt.subplots(
        2,
        1,
        figsize=(8, 7),
        height_ratios=(3, 2),
        constrained_layout=True,
    )

    for n_sites in SYSTEM_SIZES:
        jw = []
        dmrg = []
        for field in FIELDS:
            params = TFIMParameters(n_sites=n_sites, coupling=1.0, field=field)
            jw.append(jw_ground_energy(params))
            dmrg.append(solve_dmrg(params).energy)

        jw = np.asarray(jw)
        dmrg = np.asarray(dmrg)
        line = energy_ax.plot(
            FIELDS, jw, marker="x", markersize=8, label=f"JW, N={n_sites}"
        )[0]
        energy_ax.plot(
            FIELDS,
            dmrg,
            marker="+",
            linestyle="none",
            markersize=10,
            color=line.get_color(),
            label=f"DMRG, N={n_sites}",
        )
        error_ax.semilogy(
            FIELDS,
            np.maximum(np.abs(dmrg - jw), 1.0e-16),
            marker="o",
            color=line.get_color(),
            label=f"N={n_sites}",
        )

    energy_ax.set_title("Larger open-chain TFIM ground-state energy comparison")
    energy_ax.set_ylabel("Ground-state energy")
    energy_ax.grid(alpha=0.25)
    energy_ax.legend(ncols=3, fontsize=8)

    error_ax.set_xlabel("Transverse field g (J = 1)")
    error_ax.set_ylabel("|DMRG - JW|")
    error_ax.grid(alpha=0.25)
    error_ax.legend(ncols=3, fontsize=8)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180)
    print(OUTPUT)


if __name__ == "__main__":
    main()

