"""Plot small-chain TFIM ground-state energies from all reference solvers."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tfim_reference import TFIMParameters, jw_ground_energy, solve_dmrg, solve_ed


FIELDS = np.array([0.5, 1.0, 2.0])
SYSTEM_SIZES = [6, 8, 10]
OUTPUT = Path("artifacts/energy_comparison.png")


def main() -> None:
    fig, (energy_ax, error_ax) = plt.subplots(
        2,
        1,
        figsize=(8, 7),
        height_ratios=(3, 2),
        constrained_layout=True,
    )

    for n_sites in SYSTEM_SIZES:
        ed_energies = []
        jw_energies = []
        dmrg_energies = []
        for field in FIELDS:
            params = TFIMParameters(n_sites=n_sites, coupling=1.0, field=field)
            ed_energies.append(solve_ed(params).energy)
            jw_energies.append(jw_ground_energy(params))
            dmrg_energies.append(solve_dmrg(params).energy)

        ed = np.asarray(ed_energies)
        jw = np.asarray(jw_energies)
        dmrg = np.asarray(dmrg_energies)
        line = energy_ax.plot(FIELDS, ed, marker="o", label=f"ED, N={n_sites}")[0]
        energy_ax.plot(
            FIELDS,
            jw,
            marker="x",
            linestyle="none",
            markersize=8,
            color=line.get_color(),
            label=f"JW, N={n_sites}",
        )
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
            np.maximum(np.abs(jw - ed), 1.0e-16),
            marker="x",
            color=line.get_color(),
            linestyle="--",
            label=f"|JW - ED|, N={n_sites}",
        )
        error_ax.semilogy(
            FIELDS,
            np.maximum(np.abs(dmrg - ed), 1.0e-16),
            marker="+",
            markersize=8,
            color=line.get_color(),
            linestyle=":",
            label=f"|DMRG - ED|, N={n_sites}",
        )

    energy_ax.set_title("Open-chain TFIM ground-state energy comparison")
    energy_ax.set_ylabel("Ground-state energy")
    energy_ax.grid(alpha=0.25)
    energy_ax.legend(ncols=3, fontsize=8)

    error_ax.set_xlabel("Transverse field g (J = 1)")
    error_ax.set_ylabel("Absolute difference")
    error_ax.grid(alpha=0.25)
    error_ax.legend(ncols=2, fontsize=8)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180)
    print(OUTPUT)


if __name__ == "__main__":
    main()

