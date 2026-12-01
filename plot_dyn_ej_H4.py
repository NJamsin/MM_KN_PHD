#!/usr/bin/env python3
"""Plot the dynamical ejecta mass (NSBH, EOS H4) for 9 black-hole spins."""

import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from peket.kn_side import utils

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
OUTPUT_PNG = "/home/liteul/phd/NSBH/color/low_chi/plot/dyn_ej_H4.png"

# To adapt: path to the H4 EOS table (columns: Mass [Msun], Radius [km])
EOS_FILE = "EOS/H4.mr"


def load_eos(path):
    """Load the EOS as a dict {'Mass': array, 'Radius': array}.

    Adapt this function if the H4 EOS is defined differently in your notebook
    (for example, if `H4` comes from a dict already constructed in `utils`).
    """
    data = np.loadtxt(path)
    return {"Mass": data[:, 0], "Radius": data[:, 1]}


def main():
    # --- 1. Generate the grid and data ---
    m1_vals = np.linspace(4.0, 30.0, 100)  # Black-hole mass
    m2_vals = np.linspace(1.0, 3, 100)     # Neutron-star mass

    M1, M2 = np.meshgrid(m1_vals, m2_vals)

    # EOS H4
    eos = load_eos(EOS_FILE)
    R2 = np.interp(M2, eos["Mass"], eos["Radius"])
    C2 = utils.NS_compactness(M2, R2)

    # 9 spin values for the 3x3 grid
    chi_vals = np.array([-0.90, -0.68, -0.45, -0.22, 0.00, 0.22, 0.45, 0.67, 0.90])

    ej_masses = []
    for chi in chi_vals:
        dm = utils.dynamic_mass_fitting(
            mass_1_source=M1,
            mass_2_source=M2,
            compactness_2=C2,
            chi_bh=chi,
        )
        ej_masses.append(dm)

    vmax = max(dm.max() for dm in ej_masses)

    # --- 2. Configure the piecewise logarithmic scale ---
    threshold = 1e-3  # Values below this threshold (and zero) are considered "empty"

    # Bounds: 0, followed by a logarithmic scale from threshold to vmax
    log_edges = np.logspace(np.log10(threshold), np.log10(vmax), 40)
    edges = np.concatenate(([0.0], log_edges))

    # Custom colormap: first interval [0, threshold] in dark gray, remaining intervals in viridis
    n_intervals = len(edges) - 1
    viridis = plt.get_cmap("viridis", n_intervals - 1)

    zero_color = np.array([0.1, 0.1, 0.1, 1.0])
    color_list = [zero_color] + list(viridis(np.linspace(0, 1, n_intervals - 1)))
    custom_cmap = mcolors.ListedColormap(color_list)

    # BoundaryNorm assigns each interval to an exact color in the list
    norm = mcolors.BoundaryNorm(edges, ncolors=custom_cmap.N, clip=True)

    # --- 3. Plot the 3x3 multiplot ---
    fig, axes = plt.subplots(3, 3, figsize=(14, 12), sharex=True, sharey=True)
    axes_flat = axes.flatten()

    contour_ref = None

    for i, ax in enumerate(axes_flat):
        chi = chi_vals[i]
        dm = ej_masses[i]

        ax.set_facecolor("grey")

        contour_ref = ax.contourf(
            M1, M2, dm, levels=edges, cmap=custom_cmap, norm=norm, extend="max"
        )

        cs = ax.contour(
            M1, M2, dm,
            levels=[0.01, 10 ** (-1.0457574905606752)],
            colors="white", linewidths=0.8, alpha=0.6,
        )
        ax.clabel(cs, inline=True, fontsize=10, fmt=r"%.2f $M_{\odot}$", inline_spacing=1)

        ax.set_title(r"$\chi_{\mathrm{bh}} = %.2f$" % chi, fontsize=11)

        # Outer-axis labels only
        if i >= 6:
            ax.set_xlabel(r"Black Hole Mass $m_1$ ($M_\odot$)", fontsize=10)
        if i % 3 == 0:
            ax.set_ylabel(r"Neutron Star Mass $m_2$ ($M_\odot$)", fontsize=10)

    # Spacing for the colorbar
    fig.subplots_adjust(right=0.88, hspace=0.3, wspace=0.2)

    # Single colorbar
    cbar_ax = fig.add_axes([0.91, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(contour_ref, cax=cbar_ax, ticks=[0, 1e-3, 1e-2, 1e-1, vmax])
    cbar.set_label(r"Dynamical ejecta mass ($M_\odot$)", fontsize=12)

    plt.suptitle(
        r"Dynamical ejecta mass (Custom Log Scale) for Different BH Spins (EOS: H4)",
        fontsize=14, y=0.95,
    )

    os.makedirs(os.path.dirname(OUTPUT_PNG), exist_ok=True)
    plt.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")
    print(f"Figure saved: {OUTPUT_PNG}")

    plt.show()


if __name__ == "__main__":
    main()
